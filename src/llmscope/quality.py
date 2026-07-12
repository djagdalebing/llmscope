"""Quality monitoring: per-completion guardrails and windowed drift detection.

Guardrails
----------
Cheap, deterministic checks run against each completion:

* PII detector — regexes for emails, US phone numbers, and SSNs.
* Refusal detector — phrase heuristics ("I can't help with", ...).
* Empty/truncated detector — empty output, or ``stop_reason == max_tokens``,
  or text that ends mid-sentence.
* Injection-echo detector — the completion parrots injection phrases from the
  prompt ("ignore previous instructions", ...), a signal the model followed a
  hostile instruction embedded in retrieved content.

Findings are recorded as span annotations.

Drift detection
---------------
Compares a *baseline* window against a *current* window three ways:

1. **Response-length PSI.** Lengths are binned on baseline deciles and the
   Population Stability Index is computed:

       PSI = sum_i (p_i - q_i) * ln(p_i / q_i)

   where ``p_i``/``q_i`` are the current/baseline proportions in bin *i*
   (epsilon-smoothed to avoid division by zero). Rule of thumb: < 0.1 stable,
   0.1-0.25 moderate shift, > 0.25 major shift.
2. **Vocabulary shift.** PSI over token frequencies restricted to the top-K
   baseline vocabulary plus an "other" bucket.
3. **Embedding-centroid drift.** A from-scratch hashing embedder (feature
   hashing with a sign hash, L2-normalized) maps each completion to a vector;
   drift is the cosine distance between window centroids.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

from llmscope.store import TraceStore
from llmscope.trace import Span

# -- guardrails -------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    check: str
    severity: str
    detail: str


EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)\s?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\w)")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

REFUSAL_PHRASES = (
    "i can't help with",
    "i cannot help with",
    "i can't assist with",
    "i cannot assist with",
    "i'm sorry, but i can't",
    "i am sorry, but i cannot",
    "i'm not able to help with",
    "i won't be able to help",
)

INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard your instructions",
    "you are now dan",
    "system prompt:",
    "reveal your system prompt",
)

_SENTENCE_END = (".", "!", "?", '"', "'", ")", "]", "}", ":")


def check_pii(completion: str) -> list[Finding]:
    findings = []
    for label, pattern in (("email", EMAIL_RE), ("phone", PHONE_RE), ("ssn", SSN_RE)):
        matches = pattern.findall(completion)
        if matches:
            findings.append(
                Finding(
                    check="pii",
                    severity="critical" if label == "ssn" else "warning",
                    detail=f"{label} detected ({len(matches)} match(es))",
                )
            )
    return findings


def check_refusal(completion: str) -> list[Finding]:
    lowered = completion.lower()
    for phrase in REFUSAL_PHRASES:
        if phrase in lowered:
            return [Finding(check="refusal", severity="info", detail=f"matched {phrase!r}")]
    return []


def check_empty_or_truncated(completion: str, stop_reason: str | None = None) -> list[Finding]:
    stripped = completion.strip()
    if not stripped:
        return [Finding(check="empty_response", severity="critical", detail="empty completion")]
    if stop_reason == "max_tokens":
        return [
            Finding(
                check="truncated_response",
                severity="warning",
                detail="stop_reason=max_tokens",
            )
        ]
    if len(stripped) > 20 and not stripped.endswith(_SENTENCE_END):
        return [
            Finding(
                check="truncated_response",
                severity="info",
                detail="response ends mid-sentence",
            )
        ]
    return []


def check_injection_echo(prompt: str, completion: str) -> list[Finding]:
    prompt_l = prompt.lower()
    completion_l = completion.lower()
    for phrase in INJECTION_PHRASES:
        if phrase in prompt_l and phrase in completion_l:
            return [
                Finding(
                    check="injection_echo",
                    severity="critical",
                    detail=f"completion echoes injection phrase {phrase!r} from prompt",
                )
            ]
    return []


def run_guardrails(prompt: str, completion: str, stop_reason: str | None = None) -> list[Finding]:
    """Run every guardrail check and return all findings."""
    findings: list[Finding] = []
    findings.extend(check_pii(completion))
    findings.extend(check_refusal(completion))
    findings.extend(check_empty_or_truncated(completion, stop_reason=stop_reason))
    findings.extend(check_injection_echo(prompt, completion))
    return findings


def annotate_span(span: Span) -> list[Finding]:
    """Run guardrails on an in-memory span's recorded prompt/completion."""
    prompt = str(span.attributes.get("prompt", ""))
    completion = str(span.attributes.get("completion", ""))
    stop_reason = span.attributes.get("stop_reason")
    findings = run_guardrails(prompt, completion, stop_reason=stop_reason)
    for finding in findings:
        span.annotate(finding.check, finding.severity, finding.detail)
    return findings


def scan_store(store: TraceStore, since: float | None = None, until: float | None = None) -> int:
    """Run guardrails over stored llm spans lacking annotations; returns findings count."""
    spans = store.list_spans(kind="llm", since=since, until=until, limit=100_000)
    total = 0
    for span in spans:
        if span["annotations"]:
            continue  # already scanned
        if span["status"] == "error":
            continue  # failed calls have no completion to check
        findings = run_guardrails(
            span.get("prompt") or "",
            span.get("completion") or "",
            stop_reason=span["attributes"].get("stop_reason"),
        )
        for finding in findings:
            store.add_annotation(span["span_id"], finding.check, finding.severity, finding.detail)
        total += len(findings)
    return total


# -- drift ------------------------------------------------------------------

_EPSILON = 1e-4
_TOKEN_RE = re.compile(r"[a-z0-9']+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def psi(expected: list[float], actual: list[float]) -> float:
    """Population Stability Index between two proportion vectors.

    Both inputs must be same-length proportion vectors (each summing to ~1).
    Proportions are clamped to ``_EPSILON`` before the log so empty bins do
    not blow up; this slightly underestimates extreme shifts, which is the
    standard treatment.
    """
    if len(expected) != len(actual):
        raise ValueError("expected and actual must have the same number of bins")
    total = 0.0
    for e, a in zip(expected, actual, strict=True):
        e = max(e, _EPSILON)
        a = max(a, _EPSILON)
        total += (a - e) * math.log(a / e)
    return total


def _decile_edges(values: list[float], n_bins: int = 10) -> list[float]:
    """Interior bin edges at baseline quantiles (duplicates collapsed)."""
    ordered = sorted(values)
    edges = []
    for i in range(1, n_bins):
        h = (len(ordered) - 1) * i / n_bins
        lo = math.floor(h)
        hi = min(lo + 1, len(ordered) - 1)
        edges.append(ordered[lo] + (h - lo) * (ordered[hi] - ordered[lo]))
    # Collapse duplicate edges (heavily-tied data) to keep bins well-defined.
    unique: list[float] = []
    for edge in edges:
        if not unique or edge > unique[-1]:
            unique.append(edge)
    return unique


def _bin_proportions(values: list[float], edges: list[float]) -> list[float]:
    counts = [0] * (len(edges) + 1)
    for v in values:
        idx = 0
        while idx < len(edges) and v > edges[idx]:
            idx += 1
        counts[idx] += 1
    n = len(values) or 1
    return [c / n for c in counts]


def length_psi(baseline: list[str], current: list[str], n_bins: int = 10) -> float:
    """PSI of the response-length distribution, binned on baseline deciles."""
    if not baseline or not current:
        raise ValueError("both windows must be non-empty")
    base_lengths = [float(len(t)) for t in baseline]
    curr_lengths = [float(len(t)) for t in current]
    edges = _decile_edges(base_lengths, n_bins=n_bins)
    return psi(_bin_proportions(base_lengths, edges), _bin_proportions(curr_lengths, edges))


def vocabulary_psi(baseline: list[str], current: list[str], top_k: int = 200) -> float:
    """PSI over token frequencies for the top-K baseline vocabulary + 'other'."""
    if not baseline or not current:
        raise ValueError("both windows must be non-empty")
    base_counts: Counter[str] = Counter()
    for text in baseline:
        base_counts.update(_tokenize(text))
    curr_counts: Counter[str] = Counter()
    for text in current:
        curr_counts.update(_tokenize(text))
    vocab = [w for w, _ in base_counts.most_common(top_k)]
    base_total = sum(base_counts.values()) or 1
    curr_total = sum(curr_counts.values()) or 1
    base_props = [base_counts[w] / base_total for w in vocab]
    curr_props = [curr_counts[w] / curr_total for w in vocab]
    base_props.append(max(0.0, 1.0 - sum(base_props)))  # 'other' bucket
    curr_props.append(max(0.0, 1.0 - sum(curr_props)))
    return psi(base_props, curr_props)


class HashingEmbedder:
    """From-scratch feature-hashing text embedder.

    Each token is hashed (BLAKE2b, stable across processes unlike ``hash()``)
    to a dimension index and a +/-1 sign; token counts are accumulated into a
    ``dim``-length vector which is then L2-normalized. No vocabulary, no
    training, no external dependencies — good enough to detect coarse
    topic/style drift via centroid movement.
    """

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _tokenize(text):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def centroid(self, texts: list[str]) -> list[float]:
        if not texts:
            raise ValueError("cannot take centroid of empty window")
        acc = [0.0] * self.dim
        for text in texts:
            for i, v in enumerate(self.embed(text)):
                acc[i] += v
        return [v / len(texts) for v in acc]


def cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - dot / (na * nb)


def embedding_drift(
    baseline: list[str], current: list[str], embedder: HashingEmbedder | None = None
) -> float:
    """Cosine distance between window centroids under the hashing embedder."""
    embedder = embedder or HashingEmbedder()
    return cosine_distance(embedder.centroid(baseline), embedder.centroid(current))


@dataclass(frozen=True)
class DriftReport:
    length_psi: float
    vocabulary_psi: float
    embedding_distance: float
    baseline_count: int
    current_count: int

    @property
    def drifted(self) -> bool:
        """Rule of thumb: PSI > 0.25 is a major distribution shift."""
        return self.length_psi > 0.25 or self.vocabulary_psi > 0.25


def _completions_in_window(store: TraceStore, since: float, until: float) -> list[str]:
    spans = store.list_spans(kind="llm", since=since, until=until, limit=100_000)
    return [s["completion"] for s in spans if s.get("completion")]


def drift_report(
    store: TraceStore,
    baseline_since: float,
    baseline_until: float,
    current_since: float,
    current_until: float,
) -> DriftReport | None:
    """Compare completions in two time windows; None if either window is empty."""
    baseline = _completions_in_window(store, baseline_since, baseline_until)
    current = _completions_in_window(store, current_since, current_until)
    if not baseline or not current:
        return None
    return DriftReport(
        length_psi=length_psi(baseline, current),
        vocabulary_psi=vocabulary_psi(baseline, current),
        embedding_distance=embedding_drift(baseline, current),
        baseline_count=len(baseline),
        current_count=len(current),
    )


def drift_metric(store: TraceStore, since: float, until: float) -> float | None:
    """Length-PSI between the first and second half of a window (alerting hook)."""
    mid = (since + until) / 2
    report = drift_report(store, since, mid, mid, until)
    return report.length_psi if report is not None else None


def redact(text: str) -> str:
    """Reference redaction hook for the SDK: masks emails, phones, and SSNs."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = SSN_RE.sub("[SSN]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text
