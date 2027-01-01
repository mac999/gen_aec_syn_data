"""LLMClient against a local stub that mimics each vendor's HTTP API."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from src import llm_client
from src.config import DEFAULT_VLM_ANSWER_PROMPT_TEMPLATE, PipelineConfig
from src.llm_client import (LLMClient, LLMError, LLMFatalError, active_steps,
                            estimate_run,
                            missing_keys, routing_model, step_backend)
from src.pipeline import AECPipeline
from src.routing_classifier import EmbeddingRouter
from src.schemas import DocumentChunk
from src.sft_tasks import (DEFAULT_SFT_TASK_SETS, USE_CASE_SFT_TASKS,
                           resolve_tasks)
from src.sllm_dapt_engine import infer_doc_metadata
from src.sllm_sft_engine import SLLM_SFT_Engine
from src.vlm_engine import VLMEngine
from src.webview import options

KEY = "test-key-123"


def openai_ok(text):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def anthropic_ok(text):
    return {"content": [{"type": "thinking", "thinking": "hidden"},
                        {"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 100, "output_tokens": 20}}


def gemini_ok(text):
    return {"candidates": [{"content": {"parts": [
                {"text": "hidden", "thought": True}, {"text": text}]}}],
            "usageMetadata": {"promptTokenCount": 100,
                              "candidatesTokenCount": 15,
                              "thoughtsTokenCount": 5}}


def ollama_ok(text):
    return {"response": text, "message": {"content": text},
            "prompt_eval_count": 100, "eval_count": 20}


OK = {"openai": openai_ok, "llamaserver": openai_ok, "anthropic": anthropic_ok,
      "gemini": gemini_ok, "ollama": ollama_ok}


def make_chunk(text):
    return DocumentChunk(doc_id="d", chunk_index=0, page_numbers=[1],
                         text=text, char_count=len(text))


class Stub:
    """Replays queued (status, headers, body) replies; the last one repeats."""

    def __init__(self):
        self.replies, self.seen = [], []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                size = int(self.headers["Content-Length"])
                stub.seen.append((self.path, dict(self.headers),
                                  json.loads(self.rfile.read(size))))
                status, headers, body = (stub.replies.pop(0)
                                         if len(stub.replies) > 1
                                         else stub.replies[0])
                raw = json.dumps(body).encode()
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def stub(monkeypatch):
    for name in llm_client.API_KEY_ENV.values():
        monkeypatch.delenv(name, raising=False)
    s = Stub()
    s.waits = []
    monkeypatch.setattr(llm_client.time, "sleep", s.waits.append)
    yield s
    s.server.shutdown()


@pytest.fixture
def cfg(stub, tmp_path):
    return PipelineConfig(
        input_dir=tmp_path / "in", output_dir=tmp_path / "out",
        ollama_base_url=stub.url, llama_server_url=stub.url,
        gemini_base_url=stub.url, anthropic_base_url=stub.url,
        openai_base_url=stub.url, gemini_api_key=KEY, anthropic_api_key=KEY,
        openai_api_key=KEY)


def ask(cfg, backend, client=None, **kw):
    return (client or LLMClient(cfg)).complete(
        kw.pop("prompt", "Reply in JSON"), step="sft", backend=backend, **kw)


@pytest.mark.parametrize("backend", OK)
def test_text_and_usage(stub, cfg, backend):
    stub.replies = [(200, {}, OK[backend]("answer"))]
    client = LLMClient(cfg)
    assert ask(cfg, backend, client, json_mode=True) == "answer"
    row, = client.usage()
    assert (row["calls"], row["input_tokens"], row["output_tokens"]) == (1, 100, 20)


@pytest.mark.parametrize("backend,path,header", [
    ("gemini", "/models/gemini-2.5-flash:generateContent", "x-goog-api-key"),
    ("anthropic", "/v1/messages", "x-api-key"),
    ("openai", "/chat/completions", "Authorization")])
def test_key_in_header_only(stub, cfg, backend, path, header):
    stub.replies = [(200, {}, OK[backend]("x"))]
    ask(cfg, backend)
    url, headers, body = stub.seen[0]
    assert url == path
    assert KEY in {k.lower(): v for k, v in headers.items()}[header.lower()]
    assert KEY not in json.dumps(body)


@pytest.mark.parametrize("backend", ["ollama", "gemini", "anthropic", "openai"])
def test_images_are_sent(stub, cfg, backend):
    stub.replies = [(200, {}, OK[backend]("x"))]
    ask(cfg, backend, images=[b"png-bytes"])
    assert "cG5nLWJ5dGVz" in json.dumps(stub.seen[0][2])


def test_ollama_request_shape(stub, cfg):
    stub.replies = [(200, {}, ollama_ok("x"))]
    ask(cfg, "ollama", think=False, options={"num_ctx": 8192})
    path, _, body = stub.seen[0]
    assert path == "/api/generate"
    assert body == {"model": cfg.ollama_model, "prompt": "Reply in JSON",
                    "stream": False, "think": False,
                    "options": {"temperature": 0.1, "num_ctx": 8192}}


def test_rate_limit_honours_retry_after(stub, cfg):
    stub.replies = [(429, {"Retry-After": "7"}, {"error": {"message": "slow"}}),
                    (529, {}, {"error": {"message": "overloaded"}}),
                    (200, {}, anthropic_ok("ok"))]
    assert ask(cfg, "anthropic") == "ok"
    assert stub.waits[0] == 7 and 3 <= stub.waits[1] <= 5


def test_rate_limit_gives_up(stub, cfg):
    cfg.llm_rate_limit_retries = 2
    stub.replies = [(429, {"Retry-After": "9999"}, {"error": {"message": "slow"}})]
    with pytest.raises(LLMError) as err:
        ask(cfg, "openai")
    assert not isinstance(err.value, LLMFatalError)
    assert len(stub.seen) == 3 and stub.waits == [60, 60]


@pytest.mark.parametrize("status,body", [
    (401, {"error": {"message": f"Incorrect API key: {KEY}"}}),
    (429, {"error": {"code": "insufficient_quota", "message": "no quota"}})])
def test_dead_backend_is_not_called_again(stub, cfg, status, body):
    stub.replies = [(status, {}, body)]
    client = LLMClient(cfg)
    for _ in range(2):
        with pytest.raises(LLMFatalError) as err:
            ask(cfg, "openai", client)
        assert KEY not in str(err.value)
    assert len(stub.seen) == 1 and not stub.waits
    assert client.unusable("openai") and not client.unusable("gemini")


def test_refused_fields_are_learned(stub, cfg):
    stub.replies = [
        (400, {}, {"error": {"message": "Unsupported value: 'temperature'"}}),
        (400, {}, {"error": {"message": "Unknown field: max_completion_tokens"}}),
        (200, {}, openai_ok("ok"))]
    client = LLMClient(cfg)
    assert ask(cfg, "openai", client) == "ok"
    assert ask(cfg, "openai", client) == "ok"
    assert len(stub.seen) == 4
    body = stub.seen[3][2]
    assert "temperature" not in body and body["max_tokens"] == 16384


def test_step_backends():
    c = PipelineConfig(llm_backend="anthropic", vlm_output_backend="vlm")
    assert step_backend(c, "sft") == step_backend(c, "dapt_metadata") == "anthropic"
    assert step_backend(c, "vlm") == "ollama"
    c.routing_classifier = {"llm": {"model": "qwen3:30b-a3b"}}
    assert routing_model(c, step_backend(c, "routing")) == c.anthropic_model
    c.routing_classifier["llm"]["backend"] = "ollama"
    assert routing_model(c, step_backend(c, "routing")) == "qwen3:30b-a3b"
    c.llm_backend = "none"
    assert step_backend(c, "dapt_metadata") == "none"
    assert step_backend(c, "routing") == "ollama"      # names its own
    assert infer_doc_metadata([make_chunk("본문")], c) == {}
    c.routing_classifier = {"labels": {"a": ["x"]}, "llm": {"model": "m"}}
    c.corpus_routes = [{"when": {"embed_label": "a"}, "emit": ["rag"]}]
    c.dataset_mode = "dapt"
    assert active_steps(c, 1, 0) == []
    assert EmbeddingRouter(c).llm_model == ""
    c.dapt_metadata_backend = "ollama"
    assert active_steps(c, 1, 0) == ["dapt_metadata"]


def test_dapt_metadata_and_routing_follow_backend(stub, cfg):
    cfg.llm_backend = "openai"
    chunk = make_chunk("본문")
    stub.replies = [(200, {}, openai_ok('{"source_org": "국토교통부", "x": 1}'))]
    assert infer_doc_metadata([chunk], cfg) == {"source_org": "국토교통부"}
    cfg.routing_classifier = {"labels": {"form": ["a"], "clause": ["b"]},
                              "llm": {"model": "local-tag"}}
    stub.replies = [(200, {}, openai_ok("clause"))]
    assert EmbeddingRouter(cfg)._ask_llm("text") == "clause"
    assert stub.seen[-1][2]["model"] == cfg.openai_model


def test_sft_engine_on_hosted_backend(stub, cfg):
    cfg.llm_backend = "anthropic"
    text = "제3조(허용기준) 처짐은 10mm 이하로 한다. " * 5
    pair = {"instruction": "처짐 기준은 무엇인가?",
            "input": {"context": text, "metadata": {}},
            "output": {"answer": "제3조에 따르면 처짐은 10mm 이하로 한다.",
                       "evidence": [{"doc_id": "d", "section": "제3조"}],
                       "final_label": "answerable"},
            "domain_tags": [], "source_doc_ids": ["d"]}
    stub.replies = [(200, {}, anthropic_ok(json.dumps({"qa_pairs": [pair]})))]
    cfg.sft_task_set = "uc8_citation"
    engine = SLLM_SFT_Engine(cfg)
    engine.set_output_dir(cfg.output_dir)
    chunk = make_chunk(text)
    assert engine.process_chunks([chunk]) == 1
    row = json.loads(engine.jsonl_path.read_text(encoding="utf-8"))
    assert row["task_type"] in ("cited_answer", "structure", "regulation_qa")


def test_vlm_answer_and_provenance(stub, cfg, tmp_path):
    cfg.vlm_output_backend = "gemini"
    image = tmp_path / "a.png"
    image.write_bytes(b"x")
    stub.replies = [(200, {}, gemini_ok(
        '{"answer": "보가 보인다", "label": "match", "evidence": ["보"]}'))]
    engine = VLMEngine(cfg)
    out = engine._make_output("t", [image], "질문", "", ["match"])
    assert (out.answer, out.label) == ("보가 보인다", "match")
    assert engine._provenance()["vlm_model"] == cfg.gemini_model


def test_vlm_prompt_unchanged_by_the_move_to_config(cfg):
    prompt = VLMEngine(cfg)._build_vlm_prompt("질문 {x}", "", ["match", "unknown"])
    assert prompt == (
        "질문 {x}\n\n"
        "참고용 BIM 요소 속성(정답 판단의 근거로 활용):\n"
        "(제공된 속성 없음)\n\n"
        "아래 JSON 형식으로만 응답하라 (마크다운/추가 텍스트 없이):\n"
        '{"answer": "<한국어 설명>", "label": "<match|unknown>", '
        '"evidence": ["<근거1>", "<근거2>"]}')


@pytest.mark.parametrize("bad", ['{instruction} {"a": 1}', "no placeholder",
                                 "{instruction} {typo}"])
def test_bad_vlm_prompt_fails_early(cfg, bad):
    cfg.vlm_answer_prompt_template = bad
    with pytest.raises(ValueError):
        VLMEngine(cfg)


def test_task_sets():
    c = PipelineConfig()
    everything = [t.name for t in resolve_tasks(c)] + [
        t["name"] for t in USE_CASE_SFT_TASKS]
    for name in DEFAULT_SFT_TASK_SETS:
        c.sft_task_set = name
        assert {t.name for t in resolve_tasks(c)} < set(everything)
    c.sft_task_sets = {"mine": [{"name": "reasoning", "weight": 5}, "procedure"]}
    c.sft_task_set = "mine"
    assert [(t.name, t.weight) for t in resolve_tasks(c)] == [
        ("reasoning", 5.0), ("procedure", 1.0)]
    for bad in ("absent", "typo"):
        c.sft_task_sets["typo"] = ["no_such_task"]
        c.sft_task_set = bad
        with pytest.raises(ValueError):
            resolve_tasks(c)


def test_estimate_and_missing_key(stub, monkeypatch):
    c = PipelineConfig(llm_backend="openai", max_samples_per_doc=30,
                       dapt_infer_metadata=False)
    row, = estimate_run(c, 10, 0, n_supervised=4)
    assert row["calls"] == 40 and row["cost_usd"] > 0
    c.openai_model = "something-new"
    assert estimate_run(c, 10, 0)[0]["cost_usd"] is None
    c.llm_prices = {"something-new": [1, 1]}
    assert estimate_run(c, 10, 0)[0]["cost_usd"] > 0
    assert "OPENAI_API_KEY" in missing_keys(c, ["sft"])[0]
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    assert missing_keys(c, ["sft"]) == []


def test_pipeline_stops_on_missing_or_rejected_key(stub, cfg, monkeypatch):
    cfg.llm_backend = "openai"
    cfg.openai_api_key = ""
    chunk = make_chunk("본문 " * 50)
    pipe = AECPipeline(cfg)
    monkeypatch.setattr(pipe.pdf_extractor, "extract_chunks", lambda _: [chunk])
    files = [Path("a.pdf"), Path("b.pdf")]
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        pipe.run(pdf_files=files)
    assert not stub.seen
    cfg.openai_api_key = KEY
    stub.replies = [(401, {}, {"error": {"message": "bad key"}})]
    with pytest.raises(RuntimeError, match="a.pdf"):
        pipe.run(pdf_files=files)
    assert len(stub.seen) == 1


def test_webview_never_returns_keys(cfg):
    assert KEY not in json.dumps(options.describe(cfg))
    assert KEY not in json.dumps(options.mask_secrets({"openai_api_key": KEY}))
    assert options.apply_updates(cfg, {"openai_api_key": options.MASK}) == []
    assert options.apply_updates(cfg, {"openai_api_key": "new"}) == ["openai_api_key"]


def test_shipped_config():
    root = Path(__file__).resolve().parent.parent
    c = PipelineConfig.from_json(root / "config.json")
    assert (str(c.input_dir), str(c.output_dir), c.holdout_file) == ("input", "output", "")
    assert c.vlm_answer_prompt_template == DEFAULT_VLM_ANSWER_PROMPT_TEMPLATE
    # Same settings as the release config apart from the machine's own paths.
    v054 = PipelineConfig.from_json(root / "config_v054.json")
    ours = dict(c.__dict__, input_dir=0, output_dir=0, holdout_file=0,
                vlm_answer_prompt_template="")
    assert ours == dict(v054.__dict__, input_dir=0, output_dir=0, holdout_file=0)
