"""Grouping of PipelineConfig fields for the webview's options panel.

Field types are read from the dataclass itself, so a new config field needs
only a name in GROUPS here (or it lands in the catch-all "other" group).
"""
from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List

# group key -> config field names, in display order
GROUPS: List[tuple] = [
    ("common", ["input_dir", "output_dir", "dataset_mode", "doc_routing", "routing_scope",
                "max_samples_per_doc", "batch_size"]),
    ("rag", ["routing_threshold", "routing_both_margin", "rag_min_chars",
             "routing_signals"]),
    ("llm", ["llm_backend", "llm_parallel", "llm_max_retries",
             "ollama_model", "ollama_base_url", "ollama_temperature",
             "ollama_num_ctx", "ollama_num_predict", "ollama_json_mode",
             "llama_server_url", "gemini_model", "gemini_api_key",
             "anthropic_model", "anthropic_api_key", "openai_model",
             "openai_api_key", "openai_base_url", "gemini_base_url",
             "anthropic_base_url", "hosted_max_output_tokens",
             "llm_rate_limit_retries", "llm_rate_limit_max_wait",
             "llm_timeout", "llm_prices"]),
    ("sft", ["qa_per_chunk", "sft_negative_ratio", "sft_task_set",
             "sft_task_sets", "sft_tasks",
             "raft_distractors",
             "sft_prompt_template", "sft_negative_prompt_template"]),
    ("dpo", ["dpo_rejection_kinds", "dpo_overreach_text", "dpo_seed"]),
    ("star", ["star_min_score", "star_task_verifiers"]),
    ("dapt", ["dapt_infer_metadata", "dapt_metadata_backend", "dapt_dedupe"]),
    ("pdf", ["chunk_min_size", "chunk_max_size", "chunk_overlap",
             "space_gap_ratio", "ocr_enabled", "ocr_languages", "ocr_dpi",
             "ocr_use_gpu", "ocr_max_pages"]),
    ("ifc", ["ifc_render_width", "ifc_render_height", "ifc_views",
             "ifc_view_angles", "ifc_max_elements",
             "ifc_min_elements_per_group", "reuse_images"]),
    ("vlm", ["vlm_output_backend", "vlm_ollama_model", "vlm_ollama_base_url",
             "vlm_output_temperature", "vlm_output_timeout",
             "vlm_answer_prompt_template", "vlm_empty_context_text",
             "vlm_context_max_elements", "vlm_write_bim_catalog",
             "vlm_control_hint", "vlm_photo_views", "vlm_image_width",
             "vlm_image_height", "vlm_control_resolution",
             "vlm_depth_ground_plane", "vlm_ground_roughness",
             "vlm_init_from_render", "vlm_sampler", "vlm_scheduler",
             "vlm_seed", "vlm_positive_prompt", "vlm_negative_prompt",
             "vlm_trade_prompts", "vlm_tasks"]),
    ("comfyui", ["comfyui_url", "comfyui_timeout", "controlnet_model",
                 "sd_base_model", "i2i_denoise", "i2i_steps", "i2i_cfg",
                 "controlnet_strength", "controlnet_start_percent",
                 "controlnet_end_percent"]),
]

CHOICES: Dict[str, List[str]] = {
    "dataset_mode": ["sft", "dapt", "both", "dpo", "star", "rlvr", "all"],
    "llm_backend": ["ollama", "llamaserver", "gemini", "anthropic",
                    "openai", "none"],
    "vlm_output_backend": ["ollama", "gemini", "anthropic", "openai",
                           "template"],
    "routing_scope": ["document", "chunk"],
    "vlm_control_hint": ["depth", "render"],
    "ifc_views": ["perspective", "top", "front", "side"],
    "vlm_photo_views": ["perspective", "top", "front", "side"],
}

MULTILINE = {
    "sft_prompt_template", "sft_negative_prompt_template",
    "vlm_positive_prompt", "vlm_negative_prompt",
    "vlm_answer_prompt_template",
}

# Never sent to the browser: the panel shows only whether a key is stored, and
# a field left alone is not posted back.
SECRET = {"gemini_api_key", "anthropic_api_key", "openai_api_key"}
MASK = "********"


def mask_secrets(data: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of a config dict with stored keys replaced by MASK."""
    return {k: MASK if k in SECRET and v else v for k, v in data.items()}


def _kind(name: str, annotation: Any, value: Any) -> str:
    if name in ("input_dir", "output_dir"):
        return "path"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, (dict, list)):
        if name in CHOICES:
            return "multi"
        return "json"
    return "text"


def describe(config) -> List[dict]:
    """Serialise *config* into UI groups of typed, editable fields."""
    values = {f.name: getattr(config, f.name) for f in fields(config)}
    annotations = {f.name: f.type for f in fields(config)}
    seen = set()
    groups: List[dict] = []

    def make_field(name: str) -> dict:
        value = values[name]
        kind = _kind(name, annotations.get(name), value)
        if kind == "json":
            shown = json.dumps(value, ensure_ascii=False, indent=2)
        elif kind == "path":
            shown = str(value)
        else:
            shown = value
        item = {"name": name, "kind": kind, "value": shown}
        if name in CHOICES:
            item["choices"] = CHOICES[name]
        if name in MULTILINE:
            item["multiline"] = True
        if name in SECRET:
            item["secret"] = True
            item["value"] = MASK if value else ""
        return item

    for key, names in GROUPS:
        present = [n for n in names if n in values]
        seen.update(present)
        groups.append({"key": key, "fields": [make_field(n) for n in present]})

    rest = [n for n in values if n not in seen]
    if rest:
        groups.append({"key": "other",
                       "fields": [make_field(n) for n in sorted(rest)]})
    return groups


def apply_updates(config, updates: Dict[str, Any]) -> List[str]:
    """Coerce and write *updates* onto *config*. Returns the changed names."""
    values = {f.name: getattr(config, f.name) for f in fields(config)}
    changed: List[str] = []
    for name, raw in (updates or {}).items():
        if name not in values or (name in SECRET and raw == MASK):
            continue
        current = values[name]
        kind = _kind(name, None, current)
        try:
            if kind == "path":
                new = Path(str(raw))
            elif kind == "bool":
                new = raw if isinstance(raw, bool) else str(raw).lower() in ("1", "true", "yes", "on")
            elif kind == "int":
                new = int(raw)
            elif kind == "float":
                new = float(raw)
            elif kind == "json":
                new = json.loads(raw) if isinstance(raw, str) else raw
            elif kind == "multi":
                new = list(raw) if isinstance(raw, list) else [
                    s.strip() for s in str(raw).split(",") if s.strip()]
            else:
                new = str(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if new != current:
            setattr(config, name, new)
            changed.append(name)
    config.__post_init__()
    return changed
