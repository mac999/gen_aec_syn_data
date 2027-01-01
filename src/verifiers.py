"""Rule-based checks over generated answers.

Both STaR and RLVR need the same thing: a verdict on a generated answer that
is computed, not judged. What makes that possible here is that the source
chunk is available at generation time, so a claim can be checked against the
text it came from.

Each verifier returns a score in [0, 1] and a short reason. They are
deliberately shallow — they catch fabrication and missing grounding, not
semantic correctness, which no rule can settle.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

_UNITS = (r"(?:mm|cm|m|km|%|퍼센트|kg|t|톤|MPa|N|kN|℃|도|분|시간|일|개월|년|배|회|명|개|인)")
_MEASURED = re.compile(r"(?<!제)(?<![0-9.])(\d+(?:\.\d+)?)\s*(?=" + _UNITS + ")")
# Two citation conventions occur in this corpus: statutes number articles
# ("제3조"), while design standards use dotted section numbers ("232.3.1").
_ARTICLE = re.compile(r"제\s*\d+\s*조(?:의\s*\d+)?|\d+(?:\.\d+){1,3}")
_REFUSAL = re.compile(r"확인할 수 없|답할 수 없|제시된.*없|근거가 없|알 수 없")
# What a chunk can be cited by. Stricter than _ARTICLE on purpose: a dotted
# number only counts when it opens a line and a heading follows, so a date
# ("2025.9.11") or a value ("1.5 MPa") does not make a chunk look citable.
_DATE = re.compile(r"(?:19|20)\d\d\s*\.\s*\d{1,2}\s*\.\s*\d{1,2}")
_HEADING = re.compile(r"제\s*\d+\s*조(?:의\s*\d+)?|(?:^|\n)[ \t]*(\d+(?:\.\d+){1,3})(?=\s+[가-힣A-Za-z(])")


def citations_in(source: str) -> List[str]:
    """The article and section numbers a chunk carries, in order, deduplicated."""
    seen: List[str] = []
    for m in _HEADING.finditer(_DATE.sub(" ", source)):
        ref = (m.group(1) or m.group(0)).replace(" ", "").strip()
        if ref not in seen:
            seen.append(ref)
    return seen


def has_citation(source: str) -> bool:
    """Whether the source carries an article or section number at all."""
    return bool(citations_in(source))


@dataclass
class Verdict:
    score: float
    reasons: List[str]

    @property
    def passed(self) -> bool:
        return self.score >= 1.0


def _nums(text: str) -> List[str]:
    return [m.group(1) for m in _MEASURED.finditer(text)]


def measured_values(text: str) -> List[str]:
    """Public face of _nums for callers outside this module."""
    return _nums(text)


def cited_articles(text: str) -> List[str]:
    """Article/section references the citation check would recognise."""
    return [m.group(0).replace(" ", "") for m in _ARTICLE.finditer(text)]


def verify_numbers(answer: str, source: str) -> Verdict:
    """Every measured value in the answer must appear in the source."""
    claimed = _nums(answer)
    if not claimed:
        return Verdict(1.0, ["no numeric claim"])
    available = set(_nums(source))
    missing = [n for n in claimed if n not in available]
    if missing:
        return Verdict(0.0, [f"value not in source: {', '.join(missing[:3])}"])
    return Verdict(1.0, ["numbers grounded"])


def verify_citations(answer: str, source: str) -> Verdict:
    """Article references in the answer must exist in the source."""
    cited = {m.group(0).replace(" ", "") for m in _ARTICLE.finditer(answer)}
    if not cited:
        return Verdict(0.0, ["no article cited"])
    present = {m.group(0).replace(" ", "") for m in _ARTICLE.finditer(source)}
    unknown = [c for c in cited if c not in present]
    if unknown:
        return Verdict(0.0, [f"article not in source: {', '.join(unknown[:3])}"])
    return Verdict(1.0, ["citations grounded"])


def verify_refusal(answer: str, _source: str = "") -> Verdict:
    """The answer must decline rather than assert.

    A refusal phrase alone is not enough: an answer that declines and then
    states a measured value or cites an article is asserting after all, and
    training on it teaches the model to hedge while answering. Such rows made
    up 18.4% of the v0.5.3 STaR output and taught the tuned model to refuse
    60% of items it could answer, so the check now rejects them.
    """
    if not _REFUSAL.search(answer):
        return Verdict(0.0, ["did not decline"])
    if _nums(answer):
        return Verdict(0.0, ["declined but states a value"])
    # A citation is allowed only as a pointer to the missing source
    # ("…제3조 조문이 필요합니다"); a citation used to assert content
    # ("…제3조에 의하면 가능하다") is answering after all.
    for m in _ARTICLE.finditer(answer):
        tail = answer[m.end():m.end() + 18]
        if not re.search(r"필요|주(?:십시오|세요)|참조", tail):
            return Verdict(0.0, ["declined but cites an article"])
    return Verdict(1.0, ["declined"])


def verify_length(answer: str, _source: str = "", minimum: int = 20) -> Verdict:
    return Verdict(1.0, ["length ok"]) if len(answer.strip()) >= minimum \
        else Verdict(0.0, [f"under {minimum} chars"])


VERIFIERS = {
    "numbers": verify_numbers,
    "citations": verify_citations,
    "refusal": verify_refusal,
    "length": verify_length,
}

# Which checks apply to which SFT task. A task absent here gets "length" only.
TASK_VERIFIERS: Dict[str, List[str]] = {
    "regulation_qa": ["length", "numbers", "citations"],
    "procedure": ["length", "numbers"],
    "reasoning": ["length", "numbers"],
    "structure": ["length", "citations"],
    "grounded_rag": ["length", "numbers"],
    "refusal": ["length", "refusal"],
    "terminology": ["length"],
    "threshold_lookup": ["length", "numbers", "citations"],
    "cited_answer": ["length", "numbers", "citations"],
    "missing_measures": ["length", "numbers"],
    "requirement_statement": ["length", "numbers"],
    # The field value or quoted specification line is invented for the
    # question, so its figure is not in the source by design; the clause the
    # judgement rests on still has to be.
    "compliance_verdict": ["length", "citations"],
    "spec_comparison": ["length", "citations"],
}


def checks_for(task_type: str, overrides: Dict[str, List[str]] | None = None
               ) -> List[str]:
    """Which checks apply to *task_type*, config overrides winning."""
    if overrides and task_type in overrides:
        return list(overrides[task_type])
    return TASK_VERIFIERS.get(task_type, ["length"])


def verify(answer: str, source: str, task_type: str,
           names: List[str] | None = None) -> Verdict:
    """Run the checks for *task_type*; score is their mean."""
    chosen = names or TASK_VERIFIERS.get(task_type, ["length"])
    scores: List[float] = []
    reasons: List[str] = []
    for name in chosen:
        fn = VERIFIERS.get(name)
        if fn is None:
            continue
        v = fn(answer, source)
        scores.append(v.score)
        reasons.extend(f"{name}: {r}" for r in v.reasons)
    return Verdict(sum(scores) / len(scores) if scores else 0.0, reasons)
