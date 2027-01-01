"""Label vocabularies, use-case task templates and per-chunk routing."""
import json

import pytest

from src.config import PipelineConfig
from src.pipeline import AECPipeline
from src.routing_classifier import LabelVerdict
from src.schemas import DocumentChunk
from src.sft_tasks import (DEFAULT_SFT_TASKS, DEFAULT_SFT_TASK_SETS,
                           USE_CASE_SFT_TASKS, load_tasks, resolve_tasks,
                           settle_label)
from src.sllm_sft_engine import SLLM_SFT_Engine
from src.verifiers import TASK_VERIFIERS


def chunk(index, text):
    return DocumentChunk(doc_id="d", chunk_index=index, page_numbers=[1],
                         text=text, char_count=len(text))


def test_label_vocabulary():
    tasks = {t.name: t for t in load_tasks(DEFAULT_SFT_TASKS + USE_CASE_SFT_TASKS)}
    assert tasks["compliance_verdict"].labels == ("compliant", "non_compliant")
    assert tasks["spec_comparison"].labels == ("match", "mismatch")
    verdict = tasks["compliance_verdict"]
    assert settle_label(verdict, " Compliant ") == "compliant"
    assert settle_label(verdict, "answerable") is None
    assert settle_label(verdict, None) is None
    # One allowed label is stamped whatever the model wrote.
    assert settle_label(tasks["procedure"], "compliant") == "answerable"
    # A task declared without labels keeps whatever comes back.
    free = load_tasks([{"name": "x", "template": "{text}"}])[0]
    assert free.labels == () and settle_label(free, "Ambiguous") == "Ambiguous"


def test_use_case_templates_render_and_sets_resolve():
    c = PipelineConfig()
    default_names = {t["name"] for t in DEFAULT_SFT_TASKS}
    for task in load_tasks(USE_CASE_SFT_TASKS):
        assert task.name not in default_names
        assert task.name in TASK_VERIFIERS and task.labels
        prompt = task.template.format(doc_id="d", chunk_index=0, n=2,
                                      text="본문", sections="제3조")
        assert "본문" in prompt and '"qa_pairs"' in prompt
        for label in task.labels:
            assert label in prompt
    # The default mix is unchanged; the new tasks run only through a set.
    assert {t.name for t in resolve_tasks(c)} == default_names
    for name, entries in DEFAULT_SFT_TASK_SETS.items():
        c.sft_task_set = name
        assert resolve_tasks(c)[0].name == (
            entries[0]["name"] if isinstance(entries[0], dict) else entries[0])
    # A config task of the same name replaces the template, not the labels.
    c.sft_tasks = [{"name": "reasoning", "template": "own {text}"}]
    c.sft_task_set = "uc6_verdict"
    reasoning = [t for t in resolve_tasks(c) if t.name == "reasoning"][0]
    assert reasoning.template == "own {text}" and "compliant" in reasoning.labels


def test_engine_drops_out_of_vocabulary_labels(tmp_path):
    c = PipelineConfig(output_dir=tmp_path, llm_backend="ollama")
    c.sft_task_sets = {"v": ["compliance_verdict"]}
    c.sft_task_set = "v"
    engine = SLLM_SFT_Engine(c)
    text = "제3조(피복두께) 피복두께는 40 mm 이상으로 한다."
    ck = chunk(0, text)
    engine._task_obj_of_chunk[0] = engine._tasks[0]
    engine._task_of_chunk[0] = "compliance_verdict"

    def pair(label):
        return json.dumps({"qa_pairs": [{
            "instruction": "피복두께가 35 mm로 측정되었다. 적합한가?",
            "input": {"context": text, "metadata": {}},
            "output": {"answer": "제3조에 따라 40 mm 이상이어야 하므로 부적합하다.",
                       "evidence": [{"doc_id": "d", "section": "제3조"}],
                       "final_label": label}}]})

    kept = engine._parse_multi_output(pair("Non_Compliant"), ck, False)
    assert [s.output.final_label for s in kept] == ["non_compliant"]
    assert engine._parse_multi_output(pair("answerable"), ck, False) == []


class FakeClassifier:
    def __init__(self):
        self.calls = 0

    def label(self, text):
        self.calls += 1
        return LabelVerdict("form" if "서식" in text else "clause", 0.5, {})


CLAUSE = ("제{n}조(점검) 시공자는 콘크리트 타설 전에 거푸집과 동바리의 상태를 "
          "점검하고 이상이 있으면 즉시 보수하여야 한다. ")
FORM = "[별지 제1호 서식] 안전점검 결과 통보서 성명 주소 점검일 확인자 서명 또는 인 "


@pytest.fixture
def routed(tmp_path):
    c = PipelineConfig(input_dir=tmp_path / "in", output_dir=tmp_path / "out",
                       dataset_mode="dapt", llm_backend="none",
                       dapt_infer_metadata=False)
    c.routing_classifier = {"labels": {"form": ["x"], "clause": ["y"]}}
    c.corpus_routes = [
        {"name": "form", "when": {"embed_label": "form"}, "emit": ["rag"]},
        {"name": "rule", "when": {}, "emit": ["dapt", "rag"]},
    ]
    c.ensure_output_dirs()
    pipe = AECPipeline(c)
    pipe.routing_classifier = FakeClassifier()
    chunks = [chunk(0, CLAUSE.format(n=1) * 3), chunk(1, FORM * 4),
              chunk(2, CLAUSE.format(n=2) * 3)]
    pipe.pdf_extractor.extract_chunks = lambda path: chunks
    return c, pipe


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_chunk_scope_routes_each_chunk(routed, tmp_path):
    c, pipe = routed
    c.routing_scope = "chunk"
    pipe._process_pdf(tmp_path / "in" / "지침.hwp")
    out = tmp_path / "out" / "지침"
    dapt = rows(out / "dapt_training_data.jsonl")
    assert len(dapt) == 2 and all("서식" not in r["text"] for r in dapt)
    rag = rows(out / "rag_corpus.jsonl")
    assert sorted((r["chunk_index"], r["routing"]["route"]) for r in rag) == [
        (0, "rule"), (1, "form"), (2, "rule")]
    assert pipe.routing_classifier.calls == 4       # opening chunk, then each


def test_document_scope_is_unchanged(routed, tmp_path):
    c, pipe = routed
    pipe._process_pdf(tmp_path / "in" / "지침.hwp")
    out = tmp_path / "out" / "지침"
    assert len(rows(out / "dapt_training_data.jsonl")) == 3
    assert {r["routing"]["route"] for r in rows(out / "rag_corpus.jsonl")} == {"rule"}
    assert pipe.routing_classifier.calls == 1


def test_tasks_skip_chunks_lacking_what_they_require():
    from src.sft_tasks import eligible_tasks
    tasks = load_tasks(USE_CASE_SFT_TASKS)
    plain = "제1조(목적) 이 지침은 안전관리 업무의 범위를 정함을 목적으로 한다."
    listed = "제7조(조치) 다음 각 호에 따른다.\n1. 점검할 것\n2. 기록할 것\n3. 보고할 것"
    figure = "제3조(피복두께) 피복두께는 40 mm 이상으로 한다."
    names = lambda text: {t.name for t in eligible_tasks(tasks, text)}
    assert not names(plain) & {"threshold_lookup", "compliance_verdict",
                               "missing_measures"}
    assert "missing_measures" in names(listed)
    assert {"threshold_lookup", "compliance_verdict"} <= names(figure)
    with pytest.raises(ValueError, match="unknown requires"):
        load_tasks([{"name": "x", "template": "{text}", "requires": ["table"]}])
