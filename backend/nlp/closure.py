"""Review closure remarks with deterministic boilerplate and action cues."""

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from hashlib import sha256

import numpy as np

from .normalize import TAG_PARTS, WORDS, normalize_text, phonetic_key

_SIMILARITY = 0.78
_MAX_ANCHORS = 12
_MAX_POSTINGS = 128
_WORD = r"\w\u0900-\u0963\u0971-\u097f"
_ASSET = (
    r"(?:pipe(?:line)?|valve|motor|pump|hand\s*pump|tanker|meter|bulb|lamp|"
    r"cable|seal|rod|clamp|feeder|fuse|switch|panel|filter|joint|fault|leak|coupling|stretch|"
    r"service|flow|connection|supply|water|light(?:s)?)"
)
_SITE = r"(?:site|spot|premises|location|street|ward|complainant|caller)"
_ACTION = re.compile(
    rf"(?<![{_WORD}])(?:"
    rf"(?:replaced|repaired|fixed|corrected|flushed|cleaned|reconnected|primed|tested|inspected|"
    rf"clamped|switched|restored|adjusted)\s+(?:(?:the|a|an|same|broken|leaking|new|old|faulty|"
    rf"damaged|supply)\s+){{0,3}}{_ASSET}"
    rf"|{_ASSET}\s+(?:(?:has|have)\s+been\s+|(?:was|were)\s+)?(?:replaced|repaired|flushed|"
    rf"cleaned|reconnected|primed|restored|adjusted)"
    rf"|(?:inspected|checked|visited|tested|verified)\s+(?:(?:the|a|an)\s+)?{_SITE}"
    rf"|(?:checked|verified|tested)\s+(?:at|on)\s+(?:the\s+)?{_SITE}"
    r"|checked\s+for\s+(?:leaks|pressure\s+loss)"
    r"|confirmed\s+(?:restoration|water\s+flow|supply)\s+with\s+(?:the\s+)?(?:caller|resident|complainant)"
    r"|(?:स्थल|मौके)\s+पर\s+(?:दोबारा\s+)?जांच\s+(?:की\s+गई|की|करी)"
    r"|स्थल\s+की\s+जांच\s+(?:की\s+गई|की|करी)"
    r"|(?:शिकायतकर्ता|निवासी)\s+से\s+पुष्टि\s+(?:ली|की)"
    r"|(?:पाइप(?:लाइन)?|पंप|हैंडपंप|हिस्सा|सील|वाल्व|मोटर|मीटर|बल्ब|फ्यूज|क्लैंप)\s+"
    r"(?:(?:को|का|की|फिर|से|फिलहाल)\s+){0,3}"
    r"(?:बदला(?:\s+गया)?|बदली(?:\s+गई)?|ठीक\s+किया|लगाया|चालू\s+किया|चलाया\s+गया)"
    r"|(?:site|spot|mauke)\s+(?:par|pe)\s+(?:dobara\s+)?(?:service\s+)?(?:check|verify|test)\s+(?:kiya|ki|kara)"
    r"|(?:fault|pump|motor|valve|meter|pipe|bulb|seal|clamp)\s+(?:(?:abhi|filhaal|dobara)\s+){0,2}"
    r"(?:theek\s+karke|(?:theek|thik|chalu|replace)\s+(?:kiya|kar\s+diya)|laga\s+diya|lagaya|badal\s+diya)"
    r"|caller\s+ne\s+service\s+confirm\s+ki"
    rf")(?![{_WORD}])",
    re.IGNORECASE,
)
_NON_ACTION_BEFORE = re.compile(
    r"(?:\b(?:not|never|will|would|should|must|to)\s+(?:yet\s+|be\s+)?|"
    r"\b(?:will|would|should|must)\s+(?:need\s+to\s+)?(?:be\s+)?|"
    r"(?:नहीं|नही|अभी\s+तक\s+नहीं|nahin|nahi|nhi)\s+)$",
    re.IGNORECASE,
)
_NON_ACTION_AFTER = re.compile(
    r"\s+(?:not\b|never\b|pending\b|(?:nahi|nahin|nhi)\b|नहीं|नही)", re.IGNORECASE
)
_GENERIC = re.compile(
    r"\b(?:(?:complaint|case|ticket|matter|issue|grievance)\s+(?:(?:was|is|has\s+been|has)\s+)?"
    r"(?:resolved|closed|disposed(?:\s+of)?|resolve\s+kar\s+di\s+gay[iî])|"
    r"resolved\s+as\s+per\s+(?:rules|norms)|(?:necessary|required)\s+action\s+taken|"
    r"work\s+done|kaam\s+ho\s+gaya|sab\s+theek)\b|"
    r"शिकायत\s+(?:(?:का|को)\s+)?(?:निराकरण|निस्तारण|समाधान|बंद)|कार्यवाही\s+की\s+गई",
    re.IGNORECASE,
)
_GENERIC_SHORT = {
    "closed",
    "resolved",
    "done",
    "ok",
    "fixed",
    "completed",
    "disposed",
    "disposed of",
    "as per rules",
    "action taken",
    "addressed",
    "taken care of",
    "issue fixed",
    "work completed",
    "निराकरण",
    "निस्तारित",
    "समाधान",
    "समस्या दूर हुई",
    "समस्या हल",
    "काम हुआ",
    "resolve ho gaya",
    "band kar diya",
    "kaam hua",
    "sahi hai",
    "theek hai",
}
_STOP_WORDS = "a an and the their to at in on of was is it for from again ke ki ko ka hai se ne mein par aur tha thi"


@dataclass(frozen=True, slots=True)
class ActionSpan:
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class ClosureAssessment:
    cluster_id: str
    cluster_size: int
    generic_flag: bool
    concrete_action: bool
    semantic_match: float
    match_method: str
    action_spans: tuple[ActionSpan, ...]


def _words(text: str) -> str:
    return " ".join(WORDS.findall(TAG_PARTS.sub(" ", normalize_text(text)).casefold()))


def _cluster_key(text: str) -> str:
    return re.sub(r"[0-9]+", "0", _words(text))


def _grams(text: str) -> frozenset[str]:
    padded = f" {text} "
    return frozenset(padded[index : index + 3] for index in range(len(padded) - 2))


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    shared = len(left & right)
    return shared / (len(left) + len(right) - shared) if shared else 0.0


def _cluster_remarks(keys: list[str]) -> dict[str, tuple[str, int]]:
    counts = Counter(key for key in keys if key)
    signatures = {key: _grams(key) for key in sorted(counts)}
    frequencies = Counter(gram for grams in signatures.values() for gram in grams)
    postings: dict[str, list[str]] = defaultdict(list)
    representatives = {}
    group_sizes: Counter[str] = Counter()
    for key, grams in signatures.items():
        # Search bounded postings for rare anchors, with only cluster representatives indexed.
        shared_grams = (gram for gram in grams if frequencies[gram] > 1)
        anchors = sorted(shared_grams, key=lambda gram: (frequencies[gram], gram))[:_MAX_ANCHORS]
        candidates = {candidate for gram in anchors for candidate in postings.get(gram, ())}
        score, representative = max(
            (
                (
                    _jaccard(grams, signatures[candidate]),
                    candidate,
                )
                for candidate in candidates
            ),
            default=(0.0, key),
        )
        if score < _SIMILARITY:
            representative = key
            for gram in grams:
                if len(postings[gram]) < _MAX_POSTINGS:
                    postings[gram].append(key)
        representatives[key] = representative
        group_sizes[representative] += counts[key]
    cluster_ids = {
        key: f"closure-{sha256(key.encode('utf-8')).hexdigest()[:16]}" for key in group_sizes
    }
    return {
        key: (cluster_ids[representative], group_sizes[representative])
        for key, representative in representatives.items()
    }


def _actions(remark: str) -> tuple[ActionSpan, ...]:
    return tuple(
        ActionSpan(match.start(), match.end(), match.group())
        for match in _ACTION.finditer(remark)
        if not _NON_ACTION_BEFORE.search(remark[max(0, match.start() - 40) : match.start()])
        and not _NON_ACTION_AFTER.match(remark, match.end())
    )


@cache
def _stop_keys() -> frozenset[str]:
    return frozenset(phonetic_key(_STOP_WORDS).split())


def _key_grams(key: str) -> frozenset[str]:
    key = " ".join(
        word
        for word in TAG_PARTS.sub(" ", key).split()
        if word not in _stop_keys() and word.isalpha()
    )
    return _grams(key) if key else frozenset()


def _paired_cosines(
    complaints: np.ndarray | None, remarks: np.ndarray | None, length: int
) -> np.ndarray:
    if complaints is None and remarks is None:
        return np.full(length, np.nan)
    if complaints is None or remarks is None:
        raise ValueError("Provide both complaint and closure vectors.")
    if complaints.ndim != 2 or complaints.shape != remarks.shape or len(complaints) != length:
        raise ValueError("Complaint and closure vectors must have matching row-aligned shapes.")
    norms = np.linalg.norm(complaints, axis=1) * np.linalg.norm(remarks, axis=1)
    numerators = np.einsum("ij,ij->i", complaints, remarks)
    valid = np.isfinite(norms) & np.isfinite(numerators) & (norms > 0)
    scores = np.divide(numerators, norms, out=np.full(length, np.nan), where=valid)
    return np.clip(scores, 0.0, 1.0)


def analyze_closures(
    complaints: Sequence[str],
    remarks: Sequence[str | None],
    *,
    complaint_keys: Sequence[str] | None = None,
    complaint_vectors: np.ndarray | None = None,
    remark_vectors: np.ndarray | None = None,
) -> list[ClosureAssessment | None]:
    """Assess row-aligned redacted complaints and closure remarks.

    Action offsets index the supplied redacted remark. A missing, blank, or tag-only
    remark has no assessment. Zero or nonfinite vectors use phonetic fallback.
    """
    if len(complaints) != len(remarks):
        raise ValueError("Complaint and closure text must have the same number of rows.")
    if complaint_keys is not None and len(complaint_keys) != len(complaints):
        raise ValueError("Phonetic keys must be aligned with complaints.")

    unique_remarks = {remark for remark in remarks if remark}
    normalized = {remark: _cluster_key(remark) for remark in unique_remarks}
    keys = [normalized.get(remark, "") for remark in remarks]
    clusters = _cluster_remarks(keys)
    actions = {remark: _actions(remark) for remark in unique_remarks}
    generic = {
        remark: not actions[remark]
        and (normalized[remark] in _GENERIC_SHORT or bool(_GENERIC.search(normalized[remark])))
        for remark in unique_remarks
    }
    cosines = _paired_cosines(complaint_vectors, remark_vectors, len(complaints))
    remark_grams: dict[str, frozenset[str]] = {}
    assessments: list[ClosureAssessment | None] = []
    for index, (complaint, remark, key, score) in enumerate(
        zip(complaints, remarks, keys, cosines, strict=True)
    ):
        if remark is None or not key:
            assessments.append(None)
            continue
        cluster_id, cluster_size = clusters[key]
        method = "embedding_cosine"
        if not np.isfinite(score):
            method = "phonetic_lexical"
            if remark not in remark_grams:
                remark_grams[remark] = _key_grams(phonetic_key(remark))
            complaint_key = (
                phonetic_key(complaint) if complaint_keys is None else complaint_keys[index]
            )
            score = _jaccard(_key_grams(complaint_key), remark_grams[remark])
        assessments.append(
            ClosureAssessment(
                cluster_id,
                cluster_size,
                generic[remark],
                bool(actions[remark]),
                float(score),
                method,
                actions[remark],
            )
        )
    return assessments
