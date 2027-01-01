"""One client for every generation step.

SFT, DAPT metadata, document routing and VLM answers all call a model through
:class:`LLMClient`, so a backend, a retry rule or a usage counter is defined
once. Backends are plain HTTP (no vendor SDK):

    ollama       /api/generate, /api/chat when images are attached
    llamaserver  OpenAI-compatible /v1/chat/completions, text only
    gemini       generativelanguage :generateContent
    anthropic    /v1/messages
    openai       /chat/completions

Rate limits (429) and overload replies are retried with the server's
Retry-After when it sends one. Token counts come from the reply itself and are
kept per step and model. Embeddings are not generation and stay in
routing_classifier.py.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import random
import threading
import time
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

logger = logging.getLogger("AEC_Pipeline.llm_client")

HOSTED = ("gemini", "anthropic", "openai")
LOCAL = ("ollama", "llamaserver")
API_KEY_ENV = {
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}

# USD per 1M tokens (input, output), standard tier, read from the vendors'
# pricing pages on 2026-12-27. Long-context surcharges, caching and batch
# discounts are not modelled. `llm_prices` in config.json overrides or extends
# this table; a model in neither is reported as "price unknown".
DEFAULT_PRICES: Dict[str, Tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-6.3-astra": (8.0, 40.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-6.1-terra": (1.0, 5.0),
    "gpt-6-luna": (0.10, 0.50),
    # List price from 2027-01-01; half of this through 2026-12-31.
    "gemini-3.8-flash": (1.50, 7.50),
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3.1-pro-preview": (2.0, 12.0),
}

_RETRY_HOSTED = {408, 429, 500, 502, 503, 504, 529}
_RETRY_LOCAL = {429, 503}


class LLMError(RuntimeError):
    """A call failed; another attempt may succeed."""


class LLMFatalError(LLMError):
    """A call failed in a way no retry fixes: key, quota or model name."""


# ── Per-step settings ────────────────────────────────────────────────────────

def step_backend(config, step: str) -> str:
    """The backend *step* ("sft" | "dapt_metadata" | "routing" | "vlm") uses.

    Metadata and routing follow ``llm_backend`` unless they name their own.
    With ``llm_backend="none"`` they return "none" and the step is skipped: a
    run asked to use no model must not reach for a local one. A step that
    names its own backend still runs.
    """
    if step == "vlm":
        name = config.vlm_output_backend or "template"
        return {"vlm": "ollama", "none": "template"}.get(name, name)
    if step == "sft":
        return config.llm_backend
    if step == "dapt_metadata":
        own = config.dapt_metadata_backend
    else:
        spec = config.routing_classifier or {}
        own = (spec.get("llm") or {}).get("backend") or ""
    return own or config.llm_backend


def backend_model(config, backend: str, vision: bool = False) -> str:
    """The configured model name for *backend*."""
    if backend == "ollama":
        return config.vlm_ollama_model if vision else config.ollama_model
    if backend in HOSTED:
        return getattr(config, f"{backend}_model")
    return "local" if backend == "llamaserver" else ""


def api_key(config, backend: str) -> str:
    """Key for a hosted *backend*: the config field, else its env variable."""
    return (getattr(config, f"{backend}_api_key", "")
            or os.environ.get(API_KEY_ENV[backend], "")).strip()


def price_of(config, backend: str, model: str) -> Optional[Tuple[float, float]]:
    """(input, output) USD per 1M tokens; None when the price is not known."""
    if backend in LOCAL:
        return (0.0, 0.0)
    custom = (config.llm_prices or {}).get(model)
    if custom is not None:
        return (float(custom[0]), float(custom[1]))
    # A custom endpoint may serve the same name at another price.
    if backend == "openai" and "api.openai.com" not in config.openai_base_url:
        return None
    return DEFAULT_PRICES.get(model)


# ── Client ───────────────────────────────────────────────────────────────────

class LLMClient:
    """Thread-safe; share one per pipeline so usage adds up in one place."""

    def __init__(self, config) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._usage: Dict[Tuple[str, str, str], Dict[str, int]] = {}
        # A rejected key or an exhausted quota fails every later call too;
        # remembered so a long run does not repeat it for each chunk.
        self._dead: Dict[str, str] = {}
        # Request fields a model refused, dropped or renamed from then on.
        self._no_temperature: set = set()
        self._max_tokens_field: Dict[str, str] = {}

    # ── public ──────────────────────────────────────────────────────────
    def complete(
        self,
        prompt: str,
        *,
        step: str,
        backend: str,
        model: str = "",
        images: Optional[Sequence[bytes]] = None,
        json_mode: bool = False,
        temperature: float = 0.1,
        timeout: float = 0,
        base_url: str = "",
        think: Optional[bool] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Return the model's text reply to *prompt*.

        *images* are PNG bytes. *base_url*, *think* and *options* apply to
        Ollama only. Raises LLMFatalError when retrying cannot help and
        LLMError (or a requests exception) otherwise.
        """
        if backend in self._dead:
            raise LLMFatalError(self._dead[backend])
        model = model or backend_model(self.config, backend, bool(images))
        timeout = timeout or self.config.llm_timeout
        images = list(images or [])

        if backend == "ollama":
            text, used = self._ollama(prompt, model, images, json_mode,
                                      temperature, timeout, base_url, think,
                                      options)
        elif backend == "llamaserver":
            if images:
                raise LLMFatalError("llamaserver backend does not take images")
            text, used = self._chat_completions(
                backend, f"{self.config.llama_server_url.rstrip('/')}/v1",
                {}, prompt, model, images, json_mode, temperature, timeout)
        elif backend == "openai":
            text, used = self._chat_completions(
                backend, self.config.openai_base_url.rstrip("/"),
                {"Authorization": f"Bearer {self._key(backend)}"},
                prompt, model, images, json_mode, temperature, timeout)
        elif backend == "anthropic":
            text, used = self._anthropic(prompt, model, images, temperature,
                                         timeout)
        elif backend == "gemini":
            text, used = self._gemini(prompt, model, images, json_mode,
                                      temperature, timeout)
        else:
            raise LLMFatalError(f"unknown LLM backend {backend!r}")
        self._record(step, backend, model, *used)
        return text

    def unusable(self, backend: str) -> str:
        """Why *backend* can no longer be used in this run, or ""."""
        return self._dead.get(backend, "")

    def usage(self) -> List[dict]:
        """One row per (step, backend, model) with tokens and cost so far."""
        with self._lock:
            items = sorted((k, dict(v)) for k, v in self._usage.items())
        rows = []
        for (step, backend, model), n in items:
            price = price_of(self.config, backend, model)
            cost = None if price is None else round(
                (n["input_tokens"] * price[0]
                 + n["output_tokens"] * price[1]) / 1e6, 6)
            rows.append({"step": step, "backend": backend, "model": model,
                         **n, "cost_usd": cost})
        return rows

    def log_usage(self) -> None:
        for r in self.usage():
            cost = ("local" if r["backend"] in LOCAL
                    else "price unknown" if r["cost_usd"] is None
                    else f"${r['cost_usd']:.4f}")
            logger.info("LLM usage %-13s %s/%s: %d call(s), %d in + %d out "
                        "tokens, %s", r["step"], r["backend"], r["model"],
                        r["calls"], r["input_tokens"], r["output_tokens"], cost)

    def save_usage(self, path: Path, started: str) -> None:
        """Append this run's usage to *path* (a JSON list, one entry per run)."""
        rows = self.usage()
        if not rows:
            return
        try:
            runs = json.loads(path.read_text(encoding="utf-8"))
            assert isinstance(runs, list)
        except (OSError, ValueError, AssertionError):
            runs = []
        runs.append({"started": started,
                     "finished": datetime.now().isoformat(timespec="seconds"),
                     "usage": rows})
        try:
            path.write_text(json.dumps(runs, ensure_ascii=False, indent=2),
                            encoding="utf-8")
            logger.info("LLM usage written to %s", path)
        except OSError as exc:
            logger.warning("Could not write LLM usage: %s", exc)

    # ── backends ────────────────────────────────────────────────────────
    def _ollama(self, prompt, model, images, json_mode, temperature, timeout,
                base_url, think, options):
        base = (base_url or self.config.ollama_base_url).rstrip("/")
        body: Dict[str, Any] = {
            "model": model, "stream": False,
            "options": {"temperature": temperature, **(options or {})},
        }
        if json_mode:
            body["format"] = "json"
        if think is not None:
            body["think"] = think
        if images:
            body["messages"] = [{"role": "user", "content": prompt,
                                 "images": [_b64(i) for i in images]}]
            data = self._post("ollama", f"{base}/api/chat", {}, body, timeout)
            text = (data.get("message") or {}).get("content", "")
        else:
            body["prompt"] = prompt
            data = self._post("ollama", f"{base}/api/generate", {}, body, timeout)
            text = data.get("response", "")
        return text or "", (data.get("prompt_eval_count"), data.get("eval_count"))

    def _chat_completions(self, backend, base, headers, prompt, model, images,
                          json_mode, temperature, timeout):
        content: Any = prompt
        if images:
            content = [{"type": "text", "text": prompt}] + [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{_b64(i)}"}}
                for i in images]
        body: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
        }
        # OpenAI refuses json_object unless the prompt mentions JSON.
        if json_mode and (backend == "llamaserver" or "json" in prompt.lower()):
            body["response_format"] = {"type": "json_object"}
        if backend == "openai":
            body["max_completion_tokens"] = self.config.hosted_max_output_tokens
        data = self._post(backend, f"{base}/chat/completions", headers, body,
                          timeout)
        choice = (data.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            self._warn_truncated(backend, model)
        used = data.get("usage") or {}
        return ((choice.get("message") or {}).get("content") or "",
                (used.get("prompt_tokens"), used.get("completion_tokens")))

    def _anthropic(self, prompt, model, images, temperature, timeout):
        content: List[dict] = [
            {"type": "image", "source": {"type": "base64",
                                         "media_type": "image/png",
                                         "data": _b64(i)}} for i in images]
        content.append({"type": "text", "text": prompt})
        body = {
            "model": model,
            "max_tokens": self.config.hosted_max_output_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": content}],
        }
        data = self._post(
            "anthropic",
            f"{self.config.anthropic_base_url.rstrip('/')}/v1/messages",
            {"x-api-key": self._key("anthropic"),
             "anthropic-version": "2023-06-01"},
            body, timeout)
        if data.get("stop_reason") == "max_tokens":
            self._warn_truncated("anthropic", model)
        text = "".join(b.get("text", "") for b in data.get("content") or []
                       if b.get("type") == "text")
        used = data.get("usage") or {}
        return text, (used.get("input_tokens"), used.get("output_tokens"))

    def _gemini(self, prompt, model, images, json_mode, temperature, timeout):
        parts: List[dict] = [{"inlineData": {"mimeType": "image/png",
                                             "data": _b64(i)}} for i in images]
        parts.append({"text": prompt})
        gen: Dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": self.config.hosted_max_output_tokens,
        }
        if json_mode:
            gen["responseMimeType"] = "application/json"
        # The key goes in a header: in the URL it would reach error messages.
        data = self._post(
            "gemini",
            f"{self.config.gemini_base_url.rstrip('/')}/models/{model}"
            ":generateContent",
            {"x-goog-api-key": self._key("gemini")},
            {"contents": [{"role": "user", "parts": parts}],
             "generationConfig": gen},
            timeout, model=model)
        candidate = (data.get("candidates") or [{}])[0]
        if candidate.get("finishReason") == "MAX_TOKENS":
            self._warn_truncated("gemini", model)
        text = "".join(p.get("text", "")
                       for p in (candidate.get("content") or {}).get("parts") or []
                       if not p.get("thought"))
        used = data.get("usageMetadata") or {}
        # Thinking tokens are billed as output.
        return text, (used.get("promptTokenCount"),
                      (used.get("candidatesTokenCount") or 0)
                      + (used.get("thoughtsTokenCount") or 0))

    # ── transport ───────────────────────────────────────────────────────
    def _post(self, backend: str, url: str, headers: dict, body: dict,
              timeout: float, model: str = "") -> dict:
        """POST with rate-limit backoff and one-time request adjustments."""
        model = model or body.get("model", "")
        self._adjust(backend, model, body)
        retryable = _RETRY_HOSTED if backend in HOSTED else _RETRY_LOCAL
        attempts = max(0, self.config.llm_rate_limit_retries)
        attempt = 0
        while True:
            try:
                resp = requests.post(url, headers=headers, json=body,
                                     timeout=timeout)
            except requests.ConnectionError as exc:
                if backend not in HOSTED or attempt >= attempts:
                    raise LLMError(f"{backend}: cannot connect "
                                   f"({type(exc).__name__})") from exc
                self._sleep(backend, "connection error", attempt, None)
                attempt += 1
                continue
            if resp.ok:
                try:
                    return resp.json()
                except ValueError as exc:
                    raise LLMError(f"{backend}: reply is not JSON") from exc

            status, message = resp.status_code, _error_text(resp)
            if status == 400 and self._learn(backend, model, body, message):
                continue
            fatal = self._fatal_reason(backend, model, status, message)
            if fatal:
                raise LLMFatalError(fatal)
            if status in retryable and attempt < attempts:
                self._sleep(backend, f"HTTP {status}", attempt,
                            resp.headers.get("Retry-After"))
                attempt += 1
                continue
            raise LLMError(f"{backend}: HTTP {status}: {message}")

    def _sleep(self, backend: str, why: str, attempt: int,
               retry_after: Optional[str]) -> None:
        cap = self.config.llm_rate_limit_max_wait
        wait = _retry_after_seconds(retry_after)
        if wait is None:
            # Jitter keeps parallel workers from retrying in step.
            wait = 2.0 ** (attempt + 1) * random.uniform(0.75, 1.25)
        wait = min(wait, cap)
        logger.warning("%s: %s, waiting %.1fs before retry %d/%d", backend,
                       why, wait, attempt + 1, self.config.llm_rate_limit_retries)
        time.sleep(wait)

    def _adjust(self, backend: str, model: str, body: dict) -> None:
        """Apply what earlier 400 replies taught about this model."""
        if f"{backend}/{model}" in self._no_temperature:
            body.pop("temperature", None)
            body.get("generationConfig", {}).pop("temperature", None)
        field = self._max_tokens_field.get(f"{backend}/{model}")
        if field and "max_completion_tokens" in body:
            body[field] = body.pop("max_completion_tokens")

    def _learn(self, backend: str, model: str, body: dict, message: str) -> bool:
        """Fix a refused optional field; True when the call is worth resending."""
        if backend not in HOSTED:
            return False
        name, low = f"{backend}/{model}", message.lower()
        if "temperature" in low and (
                "temperature" in body
                or "temperature" in body.get("generationConfig", {})):
            logger.info("%s does not accept temperature; using its default", name)
            self._no_temperature.add(name)
        elif "max_completion_tokens" in low and "max_completion_tokens" in body:
            # OpenAI-compatible servers often know only the older name.
            self._max_tokens_field[name] = "max_tokens"
        else:
            return False
        self._adjust(backend, model, body)
        return True

    def _fatal_reason(self, backend: str, model: str, status: int,
                      message: str) -> str:
        """Why no retry can help, or "". Remembers failures of the whole backend."""
        low = message.lower()
        reason = ""
        if backend in HOSTED:
            if status in (401, 403) or (status == 400 and "api key" in low):
                # The vendor's text can quote part of the key, so it is left out.
                reason = (f"{backend}: HTTP {status}, API key rejected or not "
                          f"permitted to use '{model}'")
            elif status == 402 or "insufficient_quota" in low \
                    or "credit balance" in low:
                reason = f"{backend}: no quota or credit left on this account"
            if reason:
                with self._lock:
                    self._dead[backend] = reason
        if not reason and status == 404:
            reason = f"{backend}: model '{model}' or endpoint not found (HTTP 404)"
        return reason

    def _key(self, backend: str) -> str:
        key = api_key(self.config, backend)
        if not key:
            raise LLMFatalError(missing_key_message(backend))
        return key

    # ── bookkeeping ─────────────────────────────────────────────────────
    def _warn_truncated(self, backend: str, model: str) -> None:
        logger.warning("%s/%s stopped at the output limit; raise "
                       "hosted_max_output_tokens if replies fail to parse",
                       backend, model)

    def _record(self, step, backend, model, n_in, n_out) -> None:
        with self._lock:
            row = self._usage.setdefault(
                (step, backend, model),
                {"calls": 0, "input_tokens": 0, "output_tokens": 0})
            row["calls"] += 1
            row["input_tokens"] += int(n_in or 0)
            row["output_tokens"] += int(n_out or 0)


def missing_key_message(backend: str) -> str:
    return (f"{backend}: API key not set. Put {API_KEY_ENV[backend]} in .env "
            f"or set {backend}_api_key.")


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _error_text(resp) -> str:
    """Error code and message from a failed reply, shortened."""
    try:
        data = resp.json()
        err = data.get("error", data) if isinstance(data, dict) else data
        if isinstance(err, dict):
            text = " ".join(str(err[k]) for k in ("code", "type", "status",
                                                  "message") if err.get(k))
        else:
            text = str(err)
    except ValueError:
        text = resp.text
    return text[:300]


def _retry_after_seconds(value: Optional[str]) -> Optional[float]:
    """Retry-After as seconds; it may be a number or an HTTP date."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
        return max(0.0, when.timestamp() - time.time())
    except (TypeError, ValueError):
        return None


# ── Before a run ─────────────────────────────────────────────────────────────

# Rough sizes behind the estimate. Characters per token and output per QA pair
# were measured on the v0.5.4 rows with the o200k_base tokenizer; other
# tokenizers differ, and reasoning models bill hidden tokens on top.
_CHARS_PER_TOKEN_KO = 1.47
_CHARS_PER_TOKEN_EN = 4.0
_OUT_PER_QA = 400
_OUT_PER_VLM = 300
_TOKENS_PER_IMAGE = 1500


def estimate_tokens(text: str) -> int:
    """Approximate token count of a prompt mixing Korean and English."""
    hangul = sum(1 for c in text if "가" <= c <= "힣")
    return round(hangul * 0.55 + (len(text) - hangul) / _CHARS_PER_TOKEN_EN)


def active_steps(config, n_docs: int, n_ifcs: int) -> List[str]:
    """The model-calling steps a run over these inputs can reach."""
    steps: List[str] = []
    if n_docs:
        if config.dataset_mode != "dapt" and config.llm_backend != "none":
            steps.append("sft")
        if config.dataset_mode in ("dapt", "both", "all") \
                and config.dapt_infer_metadata \
                and step_backend(config, "dapt_metadata") != "none":
            steps.append("dapt_metadata")
        spec = config.routing_classifier or {}
        labels_used = any("embed_label" in (r.get("when") or {})
                          for r in config.corpus_routes or []
                          if isinstance(r, dict))
        if labels_used and spec.get("labels") \
                and (spec.get("llm") or {}).get("model") \
                and step_backend(config, "routing") != "none":
            steps.append("routing")
    if n_ifcs and step_backend(config, "vlm") != "template":
        steps.append("vlm")
    return steps


def missing_keys(config, steps: Sequence[str]) -> List[str]:
    """A message per hosted backend that *steps* need but has no key."""
    needed = dict.fromkeys(step_backend(config, s) for s in steps)
    return [missing_key_message(b) for b in needed
            if b in HOSTED and not api_key(config, b)]


def estimate_run(config, n_docs: int, n_ifcs: int,
                 n_supervised: Optional[int] = None) -> List[dict]:
    """Upper-bound calls and approximate tokens per step.

    Documents are not opened: every one is assumed long enough to use its full
    ``max_samples_per_doc`` budget, and routing is assumed to drop none.
    *n_supervised* excludes benchmark holdout documents from SFT. A VLM row is
    per site photo or render processed, since the number of renders is known
    only after the IFC geometry is read.
    """
    from .sft_tasks import resolve_tasks  # noqa: PLC0415

    chars = (_CHARS_PER_TOKEN_KO if "가" in config.informative_script
             else _CHARS_PER_TOKEN_EN)
    chunk = config.chunk_max_size / chars
    head = 4000 / chars
    rows: List[dict] = []
    def add(step, backend, model, calls, per_in, per_out, unit="run") -> None:
        n_in, n_out = round(calls * per_in), round(calls * per_out)
        price = price_of(config, backend, model)
        rows.append({
            "step": step, "backend": backend, "model": model, "unit": unit,
            "calls": round(calls), "input_tokens": n_in, "output_tokens": n_out,
            "cost_usd": None if price is None else
            (n_in * price[0] + n_out * price[1]) / 1e6,
        })

    for step in active_steps(config, n_docs, n_ifcs):
        backend = step_backend(config, step)
        default = backend_model(config, backend, step == "vlm")
        if step == "sft":
            docs = n_docs if n_supervised is None else n_supervised
            qa = max(1, config.qa_per_chunk)
            calls = docs * max(1, -(-config.max_samples_per_doc // qa))
            tasks = resolve_tasks(config)
            total = sum(t.weight for t in tasks)
            for model in dict.fromkeys(t.model or default for t in tasks):
                own = [t for t in tasks if (t.model or default) == model]
                weight = sum(t.weight for t in own)
                per_in = sum(t.weight / weight * (
                    estimate_tokens(t.template)
                    + chunk * {"closed_book": 0,
                               "raft": 1 + config.raft_distractors
                               }.get(t.retrieval, 1)) for t in own)
                add(step, backend, model, calls * weight / total, per_in,
                    qa * _OUT_PER_QA)
        elif step == "dapt_metadata":
            add(step, backend, default, n_docs, head + 300, 200)
        elif step == "routing":
            # Only documents inside uncertain_margin get here.
            add(step, backend, routing_model(config, backend), n_docs,
                1500 / chars + 100, 10)
        else:
            tasks = config.vlm_tasks
            for model in dict.fromkeys(t.get("model") or default for t in tasks):
                own = [t for t in tasks if (t.get("model") or default) == model]
                images = sum(len(t.get("images") or []) for t in own)
                add(step, backend, model, len(own),
                    500 + images * _TOKENS_PER_IMAGE / len(own), _OUT_PER_VLM,
                    unit="render")
    return rows


def routing_model(config, backend: str) -> str:
    """Model for the routing step.

    ``routing_classifier.llm.model`` names a model on that block's own backend.
    When the block has no backend it was written for Ollama, so a hosted
    ``llm_backend`` uses its own default model instead of an Ollama tag.
    """
    llm = (config.routing_classifier or {}).get("llm") or {}
    if llm.get("backend") or backend == "ollama":
        return str(llm.get("model") or "")
    return backend_model(config, backend)


def log_estimate(config, n_docs: int, n_ifcs: int,
                 n_supervised: Optional[int] = None) -> None:
    """Log the estimate; the total covers steps whose price is known."""
    rows = estimate_run(config, n_docs, n_ifcs, n_supervised)
    if not rows:
        logger.info("LLM estimate: no model calls in this run")
        return
    logger.info("LLM estimate (upper bound on calls, tokens approximate, "
                "retries and reasoning tokens not included):")
    for r in rows:
        cost = ("local" if r["backend"] in LOCAL
                else "price unknown (add the model to llm_prices)"
                if r["cost_usd"] is None else f"${r['cost_usd']:.2f}")
        scope = " per render" if r["unit"] == "render" else ""
        logger.info("  %-13s %s/%s: %d call(s)%s, ~%d in + ~%d out tokens, %s",
                    r["step"], r["backend"], r["model"], r["calls"], scope,
                    r["input_tokens"], r["output_tokens"], cost)
    hosted = [r for r in rows if r["backend"] in HOSTED and r["unit"] == "run"]
    if hosted and all(r["cost_usd"] is not None for r in hosted):
        logger.info("  Text steps total: ~$%.2f",
                    sum(r["cost_usd"] for r in hosted))


__all__ = ["LLMClient", "LLMError", "LLMFatalError", "HOSTED", "LOCAL",
           "active_steps", "api_key", "backend_model", "estimate_run",
           "log_estimate", "missing_keys", "price_of", "routing_model",
           "step_backend"]
