"""SFT task registry.

The pipeline originally emitted one task type (regulation QA) with the source
clause always present in the prompt. That teaches extraction from supplied
text and nothing else: a model trained on it cannot answer without retrieval,
and never learns the procedural, structural or refusal behaviour a deployed
assistant needs.

A task here is a prompt template plus a *retrieval mode* that decides what
context the prompt carries:

    open_book    the source chunk is supplied          (reading comprehension)
    closed_book  no chunk; the document is named only  (parametric recall)
    raft         the chunk plus distractor chunks      (robust RAG use)

The split follows the usual division of labour between retrieval and weights:
volatile facts (clause numbers, thresholds) stay retrievable, while stable
behaviour (procedure, terminology, structure, refusal) is trained in.
See RAFT (Zhang et al., 2024) for the distractor formulation.

Tasks are declared in config.json under ``sft_tasks``; this module supplies
the defaults and validates whatever the config provides. ``sft_task_set`` names
a group of them, so one config can serve several use cases (resolve_tasks).
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .verifiers import checks_for, has_citation, measured_values

RETRIEVAL_MODES = ("open_book", "closed_book", "raft")

# {n}, {doc_id}, {chunk_index} are filled for every task; {text} only when the
# mode supplies context. The JSON structure is identical across tasks so one
# parser handles all of them; only the field hints vary, because they are the
# strongest signal the model actually follows (a schema line saying "or empty"
# beat the instruction above it every time in practice).
def _schema(context_hint: str, evidence_hint: str, label_hint: str) -> str:
    return (
        'Respond with valid JSON only, no markdown fence:\n'
        '{{"qa_pairs": [{{"instruction": "<question in Korean>", '
        '"input": {{"context": "' + context_hint + '", '
        '"metadata": {{"project_type": "<건축|교량|터널|도로|댐|기타>", "language": "ko"}}}}, '
        '"output": {{"answer": "<answer in Korean>", '
        '"evidence": ' + evidence_hint + ', '
        '"final_label": "' + label_hint + '"}}, '
        '"domain_tags": ["<tag>", "<tag>"], "source_doc_ids": ["{doc_id}"]}}]}}'
    )


_EVIDENCE = '[{{"doc_id": "{doc_id}", "section": "<clause number exactly as cited in the answer>"}}]'
_CONTEXT = "<the sentences from the passage that support the answer, copied verbatim — never empty>"

# Grounding rules shared by every task that sees source text. They mirror the
# STaR verifiers (src/verifiers.py): a number or clause reference the checks
# cannot find in the source gets the sample rejected, so the prompt demands
# exactly what the checks will look for.
_RULES = (
    "Answer rules:\n"
    "- Each answer is 2-4 complete sentences and self-contained: state the rule, "
    "the condition it applies under, and the consequence or required action.\n"
    "- The section or clause numbers this passage carries are: {sections}. "
    "Name one of them inside the answer text itself, written exactly as "
    "listed (e.g. \"1.2.2에 따르면 ...\", \"제12조의2에 따라 ...\"), and put the "
    "same string in evidence.section. A reference that appears only in "
    "evidence.section does not count. Never cite a number that is not in "
    "the list; if the list says none, cite nothing and leave "
    "evidence.section empty.\n"
    "- Copy numeric values and their units exactly as written in the passage. "
    "Never state a number that does not appear in the passage.\n"
    "- Vary the question style across the {n} pairs (definition, criterion, "
    "procedure, consequence).\n\n"
)

_HEAD = "You generate Korean AEC training data. Write questions and answers in Korean.\n\n"


@dataclass(frozen=True)
class SFTTask:
    name: str
    retrieval: str
    template: str
    weight: float = 1.0
    # Optional per-task overrides. ``model`` lets a task run on a different
    # LLM than the run default — reasoning on a larger model, terminology on
    # a cheaper one. ``verifiers`` overrides which checks STaR and RLVR apply.
    model: str = ""
    verifiers: tuple = ()
    # The final_label values this task may emit. Empty accepts any label,
    # which is what a task declared without ``labels`` keeps doing.
    labels: tuple = ()
    # What the chunk must contain for the task to be worth asking of it:
    # "figure" (a measured value with a unit) or "list" (three or more
    # enumerated items). A judgement against a limit cannot be written from
    # a passage that states none.
    requires: tuple = ()

    def renders_context(self) -> bool:
        return self.retrieval in ("open_book", "raft")


# Default task set. Each entry trades a different capability; the weights
# spread chunks across them deterministically (see select_task).
DEFAULT_SFT_TASKS: List[Dict[str, Any]] = [
    {
        "name": "regulation_qa",
        "labels": ["answerable", "compliant", "non_compliant"],
        "retrieval": "open_book",
        "weight": 2.0,
        "template": _HEAD + (
            "Read the clause below and write {n} question-answer pairs that can be "
            "answered from it alone.\n\n" + _RULES +
            "final_label: \"answerable\" for definition/criterion/procedure questions; "
            "\"compliant\" or \"non_compliant\" only when the question asks whether a "
            "described action or design meets the clause. Never \"unanswerable\".\n\n"
            "Clause (doc_id={doc_id}, chunk={chunk_index}):\n---\n{text}\n---\n\n"
            + _schema(_CONTEXT, _EVIDENCE,
                      "<answerable|compliant|non_compliant>")
        ),
    },
    {
        "name": "procedure",
        "labels": ["answerable"],
        "retrieval": "open_book",
        "weight": 1.0,
        "template": _HEAD + (
            "From the clause below, write {n} question-answer pairs about *procedure*: "
            "the order of steps, who performs them, what triggers each step, and what "
            "must be submitted or recorded.\n\n" + _RULES +
            "Procedure-specific rules:\n"
            "- Write each answer as numbered steps (1. 2. 3.), naming the actor of "
            "every step, then one closing sentence citing the clause.\n"
            "- Procedures outlive individual threshold values, so describe the process; "
            "quote a number only when it is essential and written in the passage.\n"
            "- final_label is always \"answerable\".\n\n"
            "Clause (doc_id={doc_id}, chunk={chunk_index}):\n---\n{text}\n---\n\n"
            + _schema(_CONTEXT, _EVIDENCE, "answerable")
        ),
    },
    {
        "name": "terminology",
        "labels": ["answerable"],
        "retrieval": "closed_book",
        "weight": 1.0,
        "template": _HEAD + (
            "Using construction-domain knowledge, write {n} question-answer pairs that "
            "explain technical terms from the domain of document '{doc_id}': what the "
            "term means, the field synonyms and abbreviations for it, and how it differs "
            "from a term it is often confused with.\n\n"
            "Answer rules:\n"
            "- Each answer is 2-4 complete sentences.\n"
            "- No clause text is supplied, so do NOT cite clause numbers and do not "
            "invent them: leave evidence.section empty and input.context empty.\n"
            "- final_label is always \"answerable\".\n\n"
            + _schema("", '[{{"doc_id": "{doc_id}", "section": ""}}]', "answerable")
        ),
    },
    {
        "name": "reasoning",
        "labels": ["answerable", "compliant", "non_compliant"],
        "retrieval": "open_book",
        "weight": 1.0,
        "template": _HEAD + (
            "From the clause below, write {n} question-answer pairs that require "
            "*multi-step reasoning*: apply the clause to a concrete situation, compare "
            "two conditions, or derive a consequence.\n\n" + _RULES +
            "Reasoning-specific rules:\n"
            "- Each answer shows the intermediate steps before the conclusion: first "
            "the applicable rule with its clause number, then how the situation meets "
            "or fails each condition, then the conclusion.\n"
            "- Every number used in the steps must come from the passage; do not "
            "compute or assume values the passage does not state.\n"
            "- final_label: \"compliant\" or \"non_compliant\" when the question judges "
            "a described case; otherwise \"answerable\".\n\n"
            "Clause (doc_id={doc_id}, chunk={chunk_index}):\n---\n{text}\n---\n\n"
            + _schema(_CONTEXT, _EVIDENCE,
                      "<answerable|compliant|non_compliant>")
        ),
    },
    {
        "name": "structure",
        "labels": ["answerable"],
        "retrieval": "open_book",
        "weight": 0.5,
        "template": _HEAD + (
            "From the clause below, write {n} question-answer pairs about *document "
            "structure*: which article, paragraph or item states a given rule, what a "
            "cross-reference points to, and how the provisions are organised.\n\n" + _RULES +
            "Structure-specific rules:\n"
            "- Answers must name the full reference path exactly as written in the "
            "passage (e.g. 제12조 제2항 제1호, or 3.2.1), and only references that "
            "appear in the passage.\n"
            "- final_label is always \"answerable\".\n\n"
            "Clause (doc_id={doc_id}, chunk={chunk_index}):\n---\n{text}\n---\n\n"
            + _schema(_CONTEXT, _EVIDENCE, "answerable")
        ),
    },
    {
        "name": "refusal",
        "labels": ["unanswerable"],
        "retrieval": "raft",
        "weight": 1.0,
        "template": _HEAD + (
            "Below are several passages. Only some relate to the question you will "
            "write. Produce {n} question-answer pairs where the question is plausible "
            "for this domain but the passages do NOT contain the answer.\n\n"
            "Answer rules:\n"
            "- Begin every answer with the exact phrase "
            "\"제시된 자료만으로는 확인할 수 없습니다.\" and then state in one sentence "
            "what information would be needed to answer.\n"
            "- Never invent facts, clause numbers or values. Do not answer from "
            "general knowledge.\n"
            "- evidence is always the empty array [] and final_label is always "
            "\"unanswerable\".\n"
            "- Leave input.context empty; the pipeline attaches the passages.\n\n"
            "Passages (doc_id={doc_id}, chunk={chunk_index}):\n---\n{text}\n---\n\n"
            + _schema("", "[]", "unanswerable")
        ),
    },
    {
        "name": "grounded_rag",
        "labels": ["answerable"],
        "retrieval": "raft",
        "weight": 1.5,
        "template": _HEAD + (
            "Below are several passages; only some are relevant. Write {n} "
            "question-answer pairs answerable from the relevant passages only.\n\n"
            + _RULES +
            "RAG-specific rules:\n"
            "- Each answer starts by naming the supporting passage (e.g. "
            "\"[Passage 2]에 따르면\"), then gives the answer with its clause number.\n"
            "- Ignore the unrelated passages — do not mention their content.\n"
            "- Leave input.context empty; the pipeline attaches the passages.\n"
            "- final_label is always \"answerable\".\n\n"
            "Passages (doc_id={doc_id}, chunk={chunk_index}):\n---\n{text}\n---\n\n"
            + _schema("", _EVIDENCE, "answerable")
        ),
    },
]


# Tasks written for one kcbench use case each. They are not part of the
# default mix: a task set names them (DEFAULT_SFT_TASK_SETS), or ``sft_tasks``
# lists them. Each mirrors the answer form its use case is scored on --
# a figure with its qualifier, a verdict, a list of measures, one requirement
# sentence, an answer with its clause on a separate line -- so the prompt
# spells that form out instead of the general 2-4 sentence rule.
_CLAUSE = "Clause (doc_id={doc_id}, chunk={chunk_index}):\n---\n{text}\n---\n\n"
_CITE = (
    "- The section or clause numbers this passage carries are: {sections}. "
    "Cite only a number from that list, written exactly as listed, and put "
    "the same string in evidence.section; if the list says none, cite "
    "nothing and leave evidence.section empty.\n"
)

USE_CASE_SFT_TASKS: List[Dict[str, Any]] = [
    {
        "name": "threshold_lookup",
        "requires": ["figure"],
        "labels": ["answerable"],
        "retrieval": "open_book",
        "weight": 1.0,
        "template": _HEAD + (
            "From the clause below, write {n} question-answer pairs that each ask "
            "for one *stated limit*: a dimension, quantity, period, ratio or count "
            "the clause fixes.\n\n"
            "Rules:\n"
            "- The question names the regulated item and asks for its limit "
            "(e.g. \"...는 몇 mm 이상이어야 하는가?\"). Do not put the figure in "
            "the question.\n"
            "- The answer is one sentence: the clause number, the item, the figure "
            "with its unit copied exactly, and the qualifier the clause uses "
            "(이상, 이하, 초과, 미만, 이내). Never drop or change the qualifier.\n"
            "- Use only figures written in the passage; if the passage fixes no "
            "limit, return an empty qa_pairs array.\n"
            + _CITE +
            "- final_label is always \"answerable\".\n\n"
            + _CLAUSE + _schema(_CONTEXT, _EVIDENCE, "answerable")
        ),
    },
    {
        "name": "compliance_verdict",
        "requires": ["figure"],
        "labels": ["compliant", "non_compliant"],
        "retrieval": "open_book",
        "weight": 1.0,
        "template": _HEAD + (
            "From the clause below, write {n} *compliance judgements*. Each "
            "question reports one measured or planned value from a site and asks "
            "whether it complies with the clause.\n\n"
            "Rules:\n"
            "- Pick a limit the clause states. In the question, give a concrete "
            "field value with the same unit (e.g. \"피복두께가 35 mm로 측정되었다. "
            "규정에 적합한지 판정하시오.\"). Across the {n} pairs, make about half "
            "of the values satisfy the limit and half violate it, and place some "
            "close to the limit.\n"
            "- The answer has three parts in this order: the limit with its "
            "qualifier and clause number, the comparison of the field value with "
            "that limit, and the verdict (적합 or 부적합).\n"
            "- A value equal to the limit satisfies 이상/이하/이내 and violates "
            "초과/미만. Check this before writing the verdict.\n"
            "- The limit must be copied exactly from the passage.\n"
            + _CITE +
            "- final_label is \"compliant\" when the value meets the clause and "
            "\"non_compliant\" when it does not. No other label.\n\n"
            + _CLAUSE + _schema(_CONTEXT, _EVIDENCE, "<compliant|non_compliant>")
        ),
    },
    {
        "name": "spec_comparison",
        "labels": ["match", "mismatch"],
        "retrieval": "open_book",
        "weight": 1.0,
        "template": _HEAD + (
            "From the clause below, write {n} *specification comparisons*. Each "
            "question quotes one line of a drawing note or project specification "
            "and asks whether it agrees with the clause.\n\n"
            "Rules:\n"
            "- Write the quoted line yourself so that it addresses something the "
            "clause regulates: a material, grade, dimension, spacing, method, "
            "actor, deadline or sequence. Across the {n} pairs, make about half "
            "agree with the clause and half differ in one specific respect.\n"
            "- The instruction field carries the line inside quotation marks and "
            "then the request, in this shape: 공사시방서에 \"<the line>\"라고 "
            "적혀 있다. 이 내용이 기준과 일치하는지 판정하시오. A question that "
            "quotes no line is discarded.\n"
            "- The answer states what the clause requires with its clause number, "
            "then what the quoted line says, then 일치한다 or 일치하지 않는다 "
            "and, if not, the single point of difference. Keep the English label "
            "words out of the answer text.\n"
            "- Requirements must be copied from the passage, not recalled.\n"
            + _CITE +
            "- final_label is \"match\" when the quoted line agrees with the "
            "clause and \"mismatch\" when it does not. No other label.\n\n"
            + _CLAUSE + _schema(_CONTEXT, _EVIDENCE, "<match|mismatch>")
        ),
    },
    {
        "name": "missing_measures",
        "requires": ["list"],
        "labels": ["answerable"],
        "retrieval": "open_book",
        "weight": 1.0,
        "template": _HEAD + (
            "The clause below lists required measures, conditions or items (각 호, "
            "numbered or lettered). Write {n} *incident review* pairs from one "
            "such list; if the passage has no list of at least three items, "
            "return an empty qa_pairs array.\n\n"
            "Rules:\n"
            "- The instruction field is the finished question a site reviewer "
            "would read, in three parts: one sentence setting the scene, the "
            "measures confirmed on site as a bullet list quoted from the clause, "
            "and the request \"위 기준이 요구하지만 이행이 확인되지 않은 조치를 "
            "모두 나열하시오.\" naming the clause. It must not contain "
            "directions to a writer.\n"
            "- The answer lists every measure of the clause that the question "
            "left out, one per line, in the clause's own wording, and nothing "
            "that the clause does not list. Withhold a different subset in each "
            "pair.\n"
            "- Copy figures and units exactly as written.\n"
            "- evidence.section names the clause the list belongs to, from this "
            "list: {sections}; leave it empty if the list says none.\n"
            "- final_label is always \"answerable\".\n\n"
            + _CLAUSE + _schema(_CONTEXT, _EVIDENCE, "answerable")
        ),
    },
    {
        "name": "requirement_statement",
        "labels": ["answerable"],
        "retrieval": "open_book",
        "weight": 1.0,
        "template": _HEAD + (
            "From the clause below, write {n} question-answer pairs that each ask "
            "what the document *requires* regarding one subject.\n\n"
            "Rules:\n"
            "- The question names the document and the subject and asks what "
            "must be done (e.g. \"「{doc_id}」에 따르면, 최소수심에 관하여 무엇을 "
            "어떻게 하여야 하는가?\"). It does not quote the requirement.\n"
            "- The answer is exactly one sentence, copied from the passage as it "
            "is worded, including its figures, units and qualifier. Do not "
            "paraphrase, merge two sentences or add an explanation.\n"
            "- Choose sentences that impose an obligation (…하여야 한다, …할 것, "
            "…로 한다), not definitions or headings.\n"
            "- evidence.section names the clause the sentence is in, from this "
            "list: {sections}; leave it empty if the list says none.\n"
            "- final_label is always \"answerable\".\n\n"
            + _CLAUSE + _schema(_CONTEXT, _EVIDENCE, "answerable")
        ),
    },
    {
        "name": "cited_answer",
        "labels": ["answerable"],
        "retrieval": "open_book",
        "weight": 1.0,
        "template": _HEAD + (
            "From the clause below, write {n} question-answer pairs whose answer "
            "states a fact and, separately, the clause that states it.\n\n"
            "Rules:\n"
            "- output.answer is one string holding exactly two lines joined by a "
            "line break: first the answer itself in one full sentence, with "
            "figures and units copied exactly, then \"근거: \" followed by one "
            "clause number. Its shape is \"<answer sentence>\\n근거: <clause "
            "number>\". An answer without the 근거 line is discarded, even if "
            "evidence.section is filled in.\n"
            "- The clause number on line 2 is the heading the answer sits under "
            "in the passage, not a clause the passage merely refers to. It must "
            "be one of: {sections}, written exactly as listed, and the same "
            "string goes in evidence.section.\n"
            "- When the passage carries several clause numbers, spread the {n} "
            "questions over different ones.\n"
            "- final_label is always \"answerable\".\n\n"
            + _CLAUSE + _schema(_CONTEXT, _EVIDENCE, "answerable")
        ),
    },
]


# An enumerated item: "1.", "가.", "(1)", "①" opening a line.
_ITEM = re.compile(r"(?m)^[ \t]*(?:\d{1,2}\.|[가-하]\.|\(\d{1,2}\)|[\u2460-\u2473])")

_REQUIREMENTS = {
    "figure": lambda text: bool(measured_values(text)),
    "list": lambda text: len(_ITEM.findall(text)) >= 3,
}


def load_tasks(raw: Any) -> List[SFTTask]:
    """Validate and build the task list from config (or the defaults)."""
    entries = raw if isinstance(raw, list) and raw else DEFAULT_SFT_TASKS
    tasks: List[SFTTask] = []
    for i, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"sft_tasks[{i}] must be an object")
        name = str(item.get("name") or f"task_{i}")
        mode = str(item.get("retrieval", "open_book"))
        if mode not in RETRIEVAL_MODES:
            raise ValueError(
                f"sft_tasks[{i}] '{name}': retrieval must be one of {RETRIEVAL_MODES}")
        template = item.get("template")
        if not template:
            raise ValueError(f"sft_tasks[{i}] '{name}': template is required")
        weight = float(item.get("weight", 1.0))
        if weight <= 0:
            raise ValueError(f"sft_tasks[{i}] '{name}': weight must be > 0")
        verifiers = tuple(item.get("verifiers") or ())
        labels = tuple(str(x).strip().lower() for x in item.get("labels") or ())
        requires = tuple(str(x) for x in item.get("requires") or ())
        unknown = set(requires) - set(_REQUIREMENTS)
        if unknown:
            raise ValueError(f"sft_tasks[{i}] '{name}': unknown requires "
                             f"{sorted(unknown)}; known: {sorted(_REQUIREMENTS)}")
        tasks.append(SFTTask(name, mode, str(template), weight,
                             str(item.get("model") or ""), verifiers, labels,
                             requires))
    return tasks


def settle_label(task: Optional[SFTTask], label: Any) -> Optional[str]:
    """The label to store for a sample of *task*, or None to drop the sample.

    A task with one label is stamped with it whatever the model wrote, as the
    refusal path already does. With several, a label outside the vocabulary
    means the model answered a different question than the task asked, and
    there is no telling which of the allowed labels it meant.
    """
    if task is None or not task.labels:
        return label
    value = str(label or "").strip().lower()
    if len(task.labels) == 1:
        return task.labels[0]
    return value if value in task.labels else None


# One group per kcbench use case that trains on text; uc3 (BIM vs. site photo)
# is the VLM track and is configured by vlm_tasks. Each group leads with the
# task written for its use case and keeps a general task beside it, so the
# model does not see one answer form only.
DEFAULT_SFT_TASK_SETS: Dict[str, List[Any]] = {
    "uc1_safety": [{"name": "threshold_lookup", "weight": 2.0},
                   "regulation_qa", "procedure"],
    "uc2_rebar_spec": [{"name": "threshold_lookup", "weight": 2.0},
                       "spec_comparison", "regulation_qa"],
    "uc4_faithfulness": ["grounded_rag", "refusal", "regulation_qa"],
    "uc5_incident": [{"name": "missing_measures", "weight": 2.0},
                     "procedure", "reasoning"],
    "uc6_verdict": [{"name": "compliance_verdict", "weight": 3.0}, "reasoning"],
    "uc7_requirement": [{"name": "requirement_statement", "weight": 2.0},
                        "regulation_qa"],
    "uc8_citation": [{"name": "cited_answer", "weight": 2.0},
                     "structure", "regulation_qa"],
}


def task_sets(config) -> Dict[str, List[Any]]:
    """Built-in sets, overridden or extended by ``sft_task_sets``."""
    return {**DEFAULT_SFT_TASK_SETS, **(config.sft_task_sets or {})}


def resolve_tasks(config) -> List[SFTTask]:
    """The tasks this run uses: ``sft_tasks``, narrowed to ``sft_task_set``.

    A set entry is a task name, or an object whose keys replace those of the
    task it names ({"name": "reasoning", "weight": 2}); an object under a new
    name must be a complete task. Names are looked up in ``sft_tasks`` first,
    then in the built-in and use-case tasks.
    """
    if not config.sft_task_set:
        return load_tasks(config.sft_tasks)
    sets = task_sets(config)
    if config.sft_task_set not in sets:
        raise ValueError(f"sft_task_set '{config.sft_task_set}' is not defined; "
                         f"available: {', '.join(sorted(sets))}")
    known = {t["name"]: t for t in DEFAULT_SFT_TASKS + USE_CASE_SFT_TASKS}
    # A config task replaces the built-in template of the same name but keeps
    # its label vocabulary unless it states one.
    for t in config.sft_tasks or []:
        if t.get("name"):
            known[t["name"]] = {**{k: v for k, v in known.get(t["name"], {}).items()
                                   if k == "labels"}, **t}
    entries = []
    for entry in sets[config.sft_task_set]:
        own = entry if isinstance(entry, dict) else {"name": str(entry)}
        base = known.get(own.get("name"), {})
        if not base and "template" not in own:
            raise ValueError(f"sft_task_sets['{config.sft_task_set}']: "
                             f"unknown task '{own.get('name')}'")
        entries.append({**base, **own})
    if not entries:
        raise ValueError(f"sft_task_sets['{config.sft_task_set}'] is empty")
    return load_tasks(entries)


def eligible_tasks(tasks: List[SFTTask], source: str,
                   overrides: Optional[Dict[str, List[str]]] = None) -> List[SFTTask]:
    """The tasks whose checks *source* can satisfy.

    A chunk with no article or section number -- a form, a table, a notice --
    cannot ground a citation, so a task that verifies citations would reject
    every answer written from it. Those chunks go to the other tasks, as does
    a chunk lacking what a task ``requires``. When no task fits, the chunk
    keeps the full list rather than producing nothing.
    """
    fit = [t for t in tasks
           if all(_REQUIREMENTS[r](source) for r in t.requires)] or tasks
    if has_citation(source):
        return fit
    kept = [t for t in fit
            if "citations" not in (list(t.verifiers) or checks_for(t.name, overrides))]
    return kept or fit


def select_task(tasks: List[SFTTask], index: int, doc_id: str = "") -> SFTTask:
    """Pick a task for chunk *index*, spread by weight without an RNG.

    Deterministic so a rerun produces the same mix; a chunk always maps to the
    same task, which keeps --only-new reruns consistent. The offset per
    document matters because most documents are short: without it every one
    of them would start on the same tasks and the last bands would only be
    reached by long documents.
    """
    if not tasks:
        raise ValueError("no SFT tasks configured")
    total = sum(t.weight for t in tasks)
    offset = zlib.crc32(doc_id.encode("utf-8")) % 10_000 if doc_id else 0
    position = ((index * 997 + offset) % 10_000) / 10_000 * total  # 997: coprime stride
    upto = 0.0
    for task in tasks:
        upto += task.weight
        if position < upto:
            return task
    return tasks[-1]
