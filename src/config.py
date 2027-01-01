from __future__ import annotations
import json
import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("AEC_Pipeline.config")

# ── SFT prompt templates ─────────────────────────────────────────────────────
# Stored here (and surfaced in config.json) so users can tune generation without
# code changes, mirroring how vlm_positive_prompt/vlm_negative_prompt are handled.
# Every template MUST keep the placeholders {n}, {doc_id}, {chunk_index}, {text};
# literal JSON braces must stay doubled ({{ }}). SLLM_SFT_Engine validates this on
# start-up. Set the matching config fields to "" to fall back to these defaults.
SFT_TEMPLATE_PLACEHOLDERS = ("n", "doc_id", "chunk_index", "text")

DEFAULT_SFT_PROMPT_TEMPLATE = """\
당신은 AEC(건축·엔지니어링·건설) 분야 전문 데이터 합성기입니다.
아래 문서 청크를 읽고, 건설 법규 LLM 파인튜닝에 적합한 고품질 질문-답변 쌍을 {n}개 생성하세요.

규칙:
- 각 질문은 반드시 주어진 청크의 내용만으로 답할 수 있어야 합니다.
- 각 답변은 특정 조항, 표, 또는 수치를 반드시 인용해야 합니다.
- 질문과 답변은 반드시 한국어로 작성하세요.
- 서로 다른 관점의 질문을 생성하세요 (예: 정의, 절차, 기준, 처벌 등).
- domain_tags는 관련 AEC 도메인 태그 2~4개로 구성하세요 (예: 구조, 안전, 설비, 기계, 전기, 건축, 토목, 소방 등).
- final_label은 내용에 맞게 "compliant", "non_compliant", "answerable", "unanswerable" 중 하나로 설정하세요.
- 유효한 JSON만 응답하세요 — 마크다운 코드 펜스나 추가 텍스트 없이.

JSON 스키마:
{{
  "qa_pairs": [
    {{
      "instruction": "<구체적인 한국어 질문>",
      "input": {{
        "context": "<관련 문서 chunk 또는 조항 전문>",
        "metadata": {{"project_type": "<건축|교량|터널|도로|댐 등>", "language": "ko"}}
      }},
      "output": {{
        "answer": "<정확하고 근거 있는 한국어 답변>",
        "evidence": [
          {{
            "doc_id": "{doc_id}",
            "section": "<조항 또는 절 참조, 예: '제3조 2항'>"
          }}
        ],
        "final_label": "<compliant|non_compliant|answerable|unanswerable>"
      }},
      "domain_tags": ["<태그1>", "<태그2>"],
      "source_doc_ids": ["{doc_id}"]
    }}
  ]
}}

문서 청크 (doc_id={doc_id}, chunk={chunk_index}):
---
{text}
---

JSON 응답:"""

DEFAULT_SFT_NEGATIVE_PROMPT_TEMPLATE = """\
당신은 AEC(건축·엔지니어링·건설) 분야 전문 데이터 합성기입니다.
아래 문서 청크를 읽고, "근거 부족으로 답할 수 없는" 부정(negative) 학습 샘플 {n}개를 생성하세요.
목적: 모델이 주어진 근거만으로 답할 수 없을 때, 답을 지어내지 않고 정직하게 한계를 밝히도록 학습시키는 것입니다.

규칙:
- 각 질문은 이 청크와 같은 건설 도메인의 그럴듯한 질문이되, 청크 내용만으로는 답할 수 없어야 합니다 (필요한 수치·조항·정의가 청크에 없음).
- 답변(answer)은 반드시 "제공된 근거만으로는 답할 수 없다"는 취지로 정직하게 밝히세요. 사실을 지어내지 마세요.
- evidence 배열은 반드시 빈 배열([])로 두세요.
- final_label은 반드시 "unanswerable"로 설정하세요.
- 질문과 답변은 반드시 한국어로 작성하세요.
- 유효한 JSON만 응답하세요 — 마크다운 코드 펜스나 추가 텍스트 없이.

JSON 스키마:
{{
  "qa_pairs": [
    {{
      "instruction": "<청크로 답할 수 없는 구체적인 한국어 질문>",
      "input": {{
        "context": "<관련 문서 chunk 또는 조항 전문>",
        "metadata": {{"project_type": "<건축|교량|터널|도로|댐 등>", "language": "ko"}}
      }},
      "output": {{
        "answer": "<제공된 근거만으로는 답할 수 없다는 정직한 설명>",
        "evidence": [],
        "final_label": "unanswerable"
      }},
      "domain_tags": ["<태그1>", "<태그2>"],
      "source_doc_ids": ["{doc_id}"]
    }}
  ]
}}

문서 청크 (doc_id={doc_id}, chunk={chunk_index}):
---
{text}
---

JSON 응답:"""


# Asks the vision model for one VLM sample's answer. {instruction} is the task's
# question, {bim_context} the visible elements' properties, {labels} the task's
# verdict vocabulary joined with "|". Literal braces are doubled.
DEFAULT_VLM_ANSWER_PROMPT_TEMPLATE = """\
{instruction}

참고용 BIM 요소 속성(정답 판단의 근거로 활용):
{bim_context}

아래 JSON 형식으로만 응답하라 (마크다운/추가 텍스트 없이):
{{"answer": "<한국어 설명>", "label": "<{labels}>", "evidence": ["<근거1>", "<근거2>"]}}"""


def default_config_path(path: str | Path | None = None) -> Optional[Path]:
    """Where :meth:`PipelineConfig.load_default` would read config.json from.

    Returns None when no file exists. The webview needs the path itself so it
    can save edited options back to the same file.
    """
    if path is not None:
        candidate = Path(path)
        return candidate if candidate.exists() else None
    for candidate in (Path.cwd() / "config.json",
                      Path(__file__).resolve().parent.parent / "config.json"):
        if candidate.exists():
            return candidate
    return None


@dataclass
class PipelineConfig:
    input_dir: Path = field(default_factory=lambda: Path("./input"))
    output_dir: Path = field(default_factory=lambda: Path("./output"))

    # "sft" | "dapt" | "both" | "dpo" | "star" | "rlvr" | "all".
    # dpo, star and rlvr all derive from the SFT samples of the same run,
    # so each implies SFT generation.
    dataset_mode: str = "sft"

    # LLM backend: "ollama" | "llamaserver" | "gemini" | "anthropic" | "openai"
    # | "none". Text steps (QA, DAPT metadata, document routing) all follow it;
    # see also dapt_metadata_backend, routing_classifier.llm.backend and
    # vlm_output_backend.
    llm_backend: str = "ollama"
    llm_parallel: int = 1                 # concurrent worker threads
    qa_per_chunk: int = 3                 # QA pairs generated per chunk call

    # Ollama / sLLM 
    ollama_model: str = "llama3:8b-instruct-q4_K_M"
    ollama_base_url: str = "http://localhost:11434"
    ollama_temperature: float = 0.1
    # Set explicitly so behaviour does not depend on a hand-tuned Modelfile:
    # Ollama defaults to the model's full trained context (262 144 for qwen3),
    # which reserves tens of GB of KV cache for a 700-character chunk.
    ollama_num_ctx: int = 16384
    # The multi-QA prompt's nested schema runs to ~5 000 tokens; a lower cap
    # truncates mid-JSON and the reply cannot be parsed.
    ollama_num_predict: int = 8192
    # Grammar-enforced JSON. Off by default: on a reasoning model such as
    # qwen3 the grammar applies to the answer channel while the model spends
    # its budget in the thinking channel, and the reply comes back empty. The
    # prompt already asks for JSON and non-reasoning models honour it, so turn
    # this on only for a model you have checked.
    ollama_json_mode: bool = False

    # Hosted APIs. An empty key falls back to GEMINI_API_KEY, ANTHROPIC_API_KEY
    # or OPENAI_API_KEY (environment or .env), which keeps keys out of this file.
    # Each model serves text and VLM answers alike.
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-6"
    anthropic_base_url: str = "https://api.anthropic.com"
    openai_api_key: str = ""
    openai_model: str = "gpt-6.1-terra"
    # Any OpenAI-compatible server works here, given a key (any text if the
    # server does not check it).
    openai_base_url: str = "https://api.openai.com/v1"
    # Output limit per hosted call. Reasoning models spend it on hidden tokens
    # too, so a low value truncates the JSON.
    hosted_max_output_tokens: int = 16384
    # Extra attempts after a 429 or overload reply, and the longest single wait.
    # Separate from llm_max_retries, which covers unusable answers.
    llm_rate_limit_retries: int = 5
    llm_rate_limit_max_wait: float = 60.0
    llm_timeout: int = 900                # seconds per text call
    # {model: [input, output]} in USD per 1M tokens. Extends or overrides the
    # table in llm_client.py; affects reported costs only.
    llm_prices: dict = field(default_factory=dict)

    # llama-server
    llama_server_url: str = "http://localhost:8080"

    # Chunking
    # Which files count as documents. PDF alone was hard-coded, so a corpus
    # distributed as plain text -- eCFR, for one -- could not be ingested
    # without wrapping every section in a PDF first. Pages come from PyMuPDF
    # for .pdf, from the sections of .hwpx and .hwp (one "page" each) and
    # from the file itself for the rest; chunking, filtering and everything
    # downstream are shared.
    input_extensions: tuple = (".pdf", ".hwpx", ".hwp")

    # Where an over-long paragraph may be cut. Fixed-width windows split
    # mid-word -- 81% of chunks from a federal rule began inside a sentence,
    # and a miner that reads the phrase before a figure then takes half of
    # one ("to vehicular traffic, the vertical clearance"). Set to a sentence
    # pattern to prefer the nearest boundary; empty keeps the fixed cut.
    chunk_boundary: str = ""

    # What counts as trainable prose. The filter that drops table-of-contents
    # fragments counted Hangul characters, so an English corpus lost every
    # chunk it produced -- 6 of 6 on the first file tried. The script and the
    # threshold are settings; the defaults are the Korean behaviour unchanged.
    informative_script: str = "\uac00-\ud7a3"      # Hangul syllables
    informative_min_chars: int = 20
    # Structural junk gate. A chunk is dropped when both signals agree that
    # it is table residue: too few letters, and no run of readable words.
    # Script-independent, so a non-Korean corpus needs no new patterns.
    # Set structural_min_prose_run to 0 to disable the gate.
    structural_min_letter_ratio: float = 0.40
    structural_min_prose_run: int = 4
    # Drop chunks that are an empty official form: field labels plus the
    # print footer, with no figure or clause reference once the paper size
    # and stock weight are removed. A form that cites the article it is
    # issued under survives, which is 61% of them in the Korean corpus.
    drop_blank_forms: bool = True
    chunk_min_size: int = 100
    chunk_max_size: int = 300
    chunk_overlap: int = 100

    # Word spacing reconstruction. HWP-generated PDFs position every glyph
    # individually and write no space characters, so extracted text arrives as
    # one run-on string. A gap wider than this fraction of the median glyph
    # width is treated as a word break. 0 disables the reconstruction and falls
    # back to plain text extraction.
    space_gap_ratio: float = 0.20

    # OCR fallback — used only for PDFs with no text layer at all, so scanned
    # documents still reach the SFT/DAPT engines instead of being skipped.
    # Pages are rasterised with PyMuPDF and read with EasyOCR; the result is
    # handed to the normal chunking path unchanged.
    ocr_enabled: bool = True
    ocr_languages: str = "ko,en"     # comma-separated EasyOCR codes
    ocr_dpi: int = 200               # 200 reads 10pt print reliably; 300 is slower
    ocr_use_gpu: bool = True
    ocr_max_pages: int = 0           # 0 = no limit

    # IFC rendering 
    ifc_render_width: int = 1024
    ifc_render_height: int = 1024
    ifc_views: List[str] = field(
        default_factory=lambda: ["perspective", "top", "front"]
    )
    # (elev, azim) per view. The default perspective sits low, near eye level —
    # a steep bird's-eye angle does not read as a site photograph.
    ifc_view_angles: dict = field(
        default_factory=lambda: {
            "perspective": [18, -55],
            "top": [90, -90],
            "front": [0, -90],
            "side": [0, 0],
        }
    )
    ifc_max_elements: int = 500  # cap for rendering performance
    # Space groups smaller than this are not rendered: a lone wall or slab on
    # empty ground makes a weak training pair. The whole-model group (index 0)
    # is always kept.
    ifc_min_elements_per_group: int = 5

    # ComfyUI / VLM
    comfyui_url: str = "http://127.0.0.1:8188"
    comfyui_timeout: int = 300          # seconds to wait per image
    controlnet_model: str = "control_v11f1p_sd15_depth.pth"
    # Base SD 1.5 renders architecture flatly; a photoreal finetune is what
    # actually makes the output read as a photograph.
    sd_base_model: str = "Realistic_Vision_V6.0_NV_B1_fp16.safetensors"
    i2i_denoise: float = 1.00
    i2i_steps: int = 30
    i2i_cfg: float = 7.0
    controlnet_strength: float = 0.80
    controlnet_start_percent: float = 0.0
    controlnet_end_percent: float = 0.75

    # ── VLM image synthesis ───────────────────────────────────────────────
    # How the BIM geometry is fed to ControlNet:
    #   "depth"  — z-buffer depth map rasterised from the IFC mesh (recommended;
    #              holds the 3-D form while letting the sampler repaint texture)
    #   "render" — the colour BIM render itself (legacy; tends to leak the
    #              wireframe look straight into the output)
    vlm_control_hint: str = "depth"
    # Only these views get a synthesised photo. An orthographic plan/elevation
    # has no photographic equivalent, so the sampler re-reads it as a facade —
    # which is what made "top" outputs look 90 degrees rotated.
    vlm_photo_views: List[str] = field(default_factory=lambda: ["perspective"])
    # Fill empty depth-map pixels with an infinite ground plane at the model
    # base, giving the hint a horizon and a receding floor. Without it the
    # structure floats in a void and the sampler invents whatever fills it.
    vlm_depth_ground_plane: bool = True
    # Undulation added to that ground, as a fraction of the model's depth
    # range. 0 gives a perfectly flat plane, which renders as a paved slab.
    vlm_ground_roughness: float = 0.10
    # False → start from an empty latent so the render's flat shading cannot
    # bleed through. True → img2img from the BIM render (needs i2i_denoise < 1).
    vlm_init_from_render: bool = False
    # When ComfyUI is missing or fails, the old behaviour copied the BIM
    # render in as the "site photo" — a pair that teaches render-reading, not
    # photo-reading. Off by default; turn on only for structural dry runs.
    vlm_allow_render_copy_fallback: bool = False
    # Constructed negatives: this share of photo renders also gets one
    # "not in this photo" sample, targeting an element type the model holds
    # but the render's camera does not see (per the visibility record), so
    # the answer is true by construction. 0 disables.
    vlm_hard_negative_ratio: float = 0.0
    vlm_hard_negative_instruction: str = (
        "이 건설 현장 사진에서 {target_type} 요소가 보이는지 판단하시오.")
    vlm_hard_negative_answer: str = (
        "이 사진에서는 {target_type} 요소가 확인되지 않습니다.")
    vlm_image_width: int = 768
    vlm_image_height: int = 768
    vlm_control_resolution: int = 512   # depth-map raster size fed to ControlNet
    vlm_sampler: str = "dpmpp_2m"
    vlm_scheduler: str = "karras"
    vlm_seed: int = -1                  # -1 → derive a fresh seed per image

    # Prompts. {project_type}, {trade_type} and {view_type} are substituted.
    # Lead with the photograph and the concrete. Rebar is kept to a single
    # subordinate mention on purpose — promoting it makes the sampler tile
    # the whole frame with wire mesh.
    # Ground and concrete colour are both stated explicitly: "earth" alone
    # drifts to desert dunes, which then tint the concrete sand-coloured.
    vlm_positive_prompt: str = (
        "photograph of a {trade_type} building under construction on a "
        "{project_type} site, bare grey structural concrete frame, "
        "cool grey board-formed concrete walls and floor slabs, "
        "plywood formwork panels, a few steel props and scaffold towers, "
        "some starter rebar at slab edges, "
        "standing on dark brown compacted earth, damp churned soil with tyre ruts, "
        "patches of gravel and mud, construction dust and dirt, "
        "soft flat overcast daylight, natural muted colours, "
        "realistic photo, sharp focus, high detail, 35mm lens, "
        "architectural documentary photography"
    )
    # Five families matter: the desert drift, paved ground (the analytic ground
    # plane is a smooth surface, so it reads as concrete unless pushed), the
    # CAD look, the demolition drift, and the wire-mesh wallpaper.
    vlm_negative_prompt: str = (
        "desert, sand dunes, beach, arid landscape, sandy ground, "
        "beige concrete, sand-coloured walls, "
        "concrete pavement, paved plaza, asphalt, smooth flat floor, "
        "polished slab, tiled floor, clean swept ground, lawn, grass, "
        "wire mesh, chain link fence, dense grid, lattice, net, cage, "
        "repeating pattern, wall of rebar, forest of steel bars, "
        "clouds, dramatic sky, sunset, sunbeam, lens flare, "
        "ruins, rubble, demolition, collapsed structure, derelict, "
        "abandoned building, war damage, crumbling cracked concrete, "
        "3d render, cgi, rendering, wireframe, blueprint, cad drawing, diagram, "
        "illustration, drawing, painting, cartoon, anime, sketch, "
        "smooth plastic surface, glossy, chrome, metallic sheen, mirror, "
        "people, workers, animals, vehicles, "
        "text, watermark, logo, signature, "
        "floating objects, surreal, fantasy, distorted geometry, "
        "low quality, blurry, jpeg artifacts, oversaturated, neon colours"
    )
    # Optional per-trade prompt fragment appended to the positive prompt.
    vlm_trade_prompts: dict = field(default_factory=dict)

    # ── VLM output generation (VLM-in-the-loop) ───────────────────────────
    # BIM renders and ComfyUI site-photo synthesis are UNCHANGED; this only
    # controls how each VLMSample.output (answer/label/evidence) is produced.
    #   "ollama"   — Ollama vision model (vlm_ollama_model) on the sample images
    #   "gemini" | "anthropic" | "openai" — that API's *_model, which must
    #                accept images; key and model are shared with llm_backend
    #   "template" — fixed placeholder text (default; no model needed)
    # (llama-server is sLLM-text-only; it is not used for VLM vision output.)
    vlm_output_backend: str = "template"
    vlm_ollama_model: str = "qwen3-vl:30b"   # Ollama vision model tag (MoE 30B-A3B)
    # Ollama endpoint for the vision model. Empty → reuse ollama_base_url (one
    # server serves both text + vision). Set to a separate host/port to run the
    # VLM on its own Ollama server (e.g. pinned to a second GPU).
    vlm_ollama_base_url: str = ""
    vlm_output_temperature: float = 0.2
    vlm_output_timeout: int = 180            # seconds per VLM call
    # Prompt around each task's instruction. Empty = the built-in template,
    # DEFAULT_VLM_ANSWER_PROMPT_TEMPLATE above, which names the placeholders.
    vlm_answer_prompt_template: str = ""
    vlm_empty_context_text: str = "(제공된 속성 없음)"
    # BIM element properties are passed to the VLM as grounding context (they are
    # NOT written into the sample). Cap how many elements go into that text.
    vlm_context_max_elements: int = 10
    # Write a per-IFC sidecar catalog of element properties — an audit/verification
    # asset (a plain dump of IFCElementInfo, never a rule engine).
    vlm_write_bim_catalog: bool = True
    # Per-task dataset spec: each entry emits one VLMSample per eligible render.
    #   task_type   — free label stored on the sample
    #   images      — which images to attach, from {"bim", "site"} (order kept)
    #   instruction — task prompt; {project_type}/{trade_type}/{view_type} filled
    #   labels      — allowed values for output.label, injected into the VLM
    #                 prompt so the answer's verdict suits the task (optional;
    #                 defaults to the match/mismatch set when omitted)
    vlm_tasks: List[dict] = field(
        default_factory=lambda: [
            {
                "task_type": "site_description",
                "images": ["site"],
                "instruction": (
                    "이 건설 현장 사진을 보고 보이는 구조 요소와 공정(시공) 상태를 "
                    "구체적으로 설명하라."
                ),
                "labels": ["clear", "partial", "unclear"],
            },
            {
                "task_type": "element_detection",
                "images": ["site"],
                "instruction": (
                    "현장 사진에서 보이는 구조 요소(보, 기둥, 슬래브, 벽, 계단 등)를 "
                    "찾아 종류별로 나열하고 각 식별 근거를 제시하라."
                ),
                "labels": ["detected", "partial", "none"],
            },
            {
                "task_type": "material_identification",
                "images": ["site"],
                "instruction": (
                    "현장 사진에 나타난 주요 구조 재료와 공법을 식별하라 "
                    "(예: 철근콘크리트, 철골, 복합구조)."
                ),
                "labels": ["철근콘크리트", "철골", "복합구조", "기타"],
            },
            {
                "task_type": "progress_assessment",
                "images": ["site"],
                "instruction": (
                    "이 현장의 시공 진행 단계(기초/골조/마감 등)와 대략적인 완료도를 "
                    "근거와 함께 평가하라."
                ),
                "labels": ["foundation", "structure", "finishing", "completed"],
            },
            {
                "task_type": "bim_site_comparison",
                "images": ["bim", "site"],
                "instruction": (
                    "첫 번째 BIM 렌더링과 두 번째 현장 사진을 비교하여, 설계 대비 "
                    "현장의 일치/불일치 요소를 근거와 함께 구체적으로 설명하라."
                ),
                "labels": ["match", "partial_match", "mismatch", "unknown"],
            },
        ]
    )

    # ── sLLM SFT prompt customisation ─────────────────────────────────────
    # User-editable QA-generation templates. Empty string → built-in default.
    # Keep placeholders {n} {doc_id} {chunk_index} {text}; double literal braces.
    sft_prompt_template: str = DEFAULT_SFT_PROMPT_TEMPLATE
    sft_negative_prompt_template: str = DEFAULT_SFT_NEGATIVE_PROMPT_TEMPLATE
    # Fraction (0.0–1.0) of chunks that generate "unanswerable" negative samples
    # instead of positive QA pairs. 0.0 disables negatives (backward-compatible).
    sft_negative_ratio: float = 0.0

    # Refusal twins. Instead of asking the model to invent an unanswerable
    # question (unverifiable — the v0.5.3 rows taught blanket refusal), reuse
    # a grounded_rag QA whose answer verified against its chunk: same
    # question, context rebuilt WITHOUT the golden passage, answer replaced by
    # the refusal template. Answerability is then guaranteed by construction
    # on both sides of the pair. Ratio is the fraction of grounded_rag chunks
    # that also emit a twin, selected deterministically by chunk index.
    refusal_twin_ratio: float = 0.0
    # {doc} and {section} are filled from the source row; a missing section
    # drops the second sentence down to the document name alone.
    refusal_twin_answer: str = ("제시된 자료만으로는 확인할 수 없습니다. "
                                "{doc}의 {section} 조문이 필요합니다.")

    # Task mix. Empty list -> sft_tasks.DEFAULT_SFT_TASKS. Each entry is
    # {name, retrieval, template, weight}; retrieval is open_book |
    # closed_book | raft. A single open_book task reproduces the old
    # behaviour, which taught extraction from supplied text and nothing else.
    sft_tasks: list = field(default_factory=list)
    # Name of a task group to run instead of all of sft_tasks; "" = all.
    # Built-in groups (uc1_safety, ...) are in sft_tasks.DEFAULT_SFT_TASK_SETS;
    # sft_task_sets adds or replaces groups: {name: [task name or object]}.
    sft_task_set: str = ""
    sft_task_sets: dict = field(default_factory=dict)
    # Passages added beside the answering one in raft prompts.
    raft_distractors: int = 3

    # DPO preference pairs. Rejections are constructed from the accepted
    # answer, never judged by a model: unsupported (citation removed),
    # fabricated (a threshold altered), overreach (answering when the
    # correct response is to decline).
    dpo_rejection_kinds: list = field(
        default_factory=lambda: ["unsupported", "fabricated", "overreach"])
    dpo_seed: int = 20260926

    # Document routing. Frequently amended regulations are better retrieved
    # than memorised, so they can be diverted from the training writers to a
    # retrieval corpus. "auto" scores each document; "train"/"retrieve"/"both"
    # force one route for the whole run.
    doc_routing: str = "train"
    routing_threshold: float = 2.0
    routing_both_margin: float = 1.0
    rag_min_chars: int = 120

    # Reuse images that already exist on disk instead of regenerating them.
    # Renders are cheap but diffusion photographs are not — a corpus takes
    # days of GPU time — so a rerun for the text datasets should not redo
    # them. Matching is by output filename, which is deterministic.
    reuse_images: bool = False

    # STaR keeps only generations that verify against their source; RLVR
    # exports the same checks as a computable reward for an RL loop.
    # kcbench holdout manifest (ground_truth_*/holdout.json). When set, the
    # documents its pdf_documents[*].generated_dir names are excluded from
    # SFT/STaR/DPO/RLVR generation — their text must not leak into training
    # rows that the benchmark then evaluates. DAPT and the retrieval corpus
    # keep them: the benchmark's open-book track retrieves from the corpus,
    # and holding documents out of it would change what retrieval can see.
    # Empty string disables the filter.
    holdout_file: str = ""

    # Stamped into every row's top-level `version` so a mixed directory of
    # releases stays attributable row by row.
    generator_version: str = ""

    star_min_score: float = 1.0
    # Upper bound on a task type's share of the verified STaR output, per
    # document, e.g. {"refusal": 0.08}. Empty dict disables the cap.
    star_task_share_cap: dict = field(default_factory=dict)
    # Which checks each task's answers must pass. Empty -> verifiers.TASK_VERIFIERS.
    star_task_verifiers: dict = field(default_factory=dict)

    # Rejected answer used for the "overreach" DPO kind: confident phrasing
    # where the correct behaviour was to decline.
    dpo_overreach_text: str = (
        "제시된 조문에 따르면 해당 기준은 일반적으로 적용되며, "
        "관련 규정에서 정한 값을 따르면 됩니다."
    )

    # Volatility signals for --doc-routing auto. Empty -> the built-in table
    # in doc_routing.py. Each entry: {name, weight, pattern}; positive weight
    # argues for retrieval, negative for training.
    routing_signals: list = field(default_factory=list)

    # Declarative document -> corpus mapping, same shape as sft_tasks. Each
    # entry is {name, when, emit}: `when` selects documents (glob on the path,
    # regex on the file name; empty matches everything, which is how the last
    # entry becomes the default), `emit` lists the corpora to write from
    # doc_routing.CORPORA. Rules are tried in order and the first match wins.
    # Empty list keeps the scored train/both/retrieve behaviour unchanged.
    corpus_routes: list = field(default_factory=list)

    # What a content rule (embed_label) is judged on. "document" labels the
    # opening chunk and routes the whole file by it. "chunk" labels every
    # chunk and routes each by its own label, at one embedding call per
    # chunk; chunks no content rule claims follow the path rules and the
    # scorer. Without a content rule the two are the same.
    routing_scope: str = "document"

    # Content-based labelling used by corpus_routes' `embed_label` condition.
    # {model, prefix, labels: {name: [example passages]}, uncertain_margin,
    #  llm: {backend, model, prompt_template, temperature}}. The llm block is the
    # cascade's last stage: it is asked only about documents whose top two
    # labels sit inside uncertain_margin (15% of the measured sample), and
    # its prompt is a config string for the same reason the SFT prompts are.
    # The examples decide the quality: drawn from the corpus being routed it
    # reached 97% on form-vs-clause, hand-written and without the model's
    # prefix it fell to 53%. Empty labels disables the classifier and the
    # scored path is used instead.
    routing_classifier: dict = field(default_factory=dict)

    # Processing limits
    max_samples_per_doc: int = 50
    batch_size: int = 5

    # LLM retry logic 
    llm_max_retries: int = 3

    # DAPT corpus 
    # Fill source_type/source_org/source_date/project_type/domain_tags/license
    # with one LLM call per document; they shipped empty otherwise.
    dapt_infer_metadata: bool = True
    dapt_metadata_backend: str = ""       # "" = same as llm_backend
    dapt_dedupe: bool = True              # drop repeated chunks by raw_hash

    def __post_init__(self) -> None:
        if isinstance(self.input_dir, str):
            self.input_dir = Path(self.input_dir)
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)

    # Derived output sub-paths
    @property
    def sft_output_dir(self) -> Path:
        return self.output_dir / "sft_dataset"

    @property
    def vlm_output_dir(self) -> Path:
        return self.output_dir / "vlm_dataset"

    @property
    def bim_render_dir(self) -> Path:
        return self.vlm_output_dir / "images" / "bim_render"

    @property
    def site_photo_dir(self) -> Path:
        return self.vlm_output_dir / "images" / "site_photo"

    def file_output_dir(self, stem: str, kind: str = "",
                        subdir: Optional[Path] = None) -> Path:
        """
        Per-input-file output directory, e.g. ``output/<stem>/``.

        *stem* is the input file name without extension. Every dataset derived
        from one input shares this directory: the three writers already use
        distinct file names (``sllm_training_data.jsonl``,
        ``dapt_training_data.jsonl``, ``vlm_training_data.jsonl``), so a
        ``_sft`` / ``_dapt`` / ``_vlm`` suffix never prevented a collision — it
        only doubled the directory count. *kind* is kept for call-site
        readability and no longer affects the path.

        *subdir* mirrors the input tree: a corpus organised as
        ``input/03_safety/rule.pdf`` writes to ``output/03_safety/rule/``
        rather than flattening every category into one directory. Input
        discovery is recursive, so without this a few hundred folders collapse
        into a single listing and the category a file came from is lost.
        """
        base = self.output_dir if subdir is None else self.output_dir / subdir
        return base / stem

    def relative_subdir(self, path: Path) -> Optional[Path]:
        """
        Where *path* sits inside ``input_dir``, or None when it is elsewhere.

        Explicit ``--pdf``/``--ifc`` arguments may point outside the input
        tree; those keep the flat layout.
        """
        try:
            relative = path.resolve().parent.relative_to(self.input_dir.resolve())
        except (ValueError, OSError):
            return None
        return None if relative == Path(".") else relative

    def ensure_output_dirs(self) -> None:
        """Create the output root. Per-file sub-directories are made on demand."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Output root ready: %s", self.output_dir)

    # Serialisation 
    @classmethod
    def load_default(cls, path: str | Path | None = None) -> "PipelineConfig":
        """
        Build a config from the project's config.json if present, otherwise
        fall back to the built-in dataclass defaults.

        path: explicit JSON path; when None, searches (in order) the current
              working directory and the project root (the directory containing
              this ``src/`` package). The cwd lookup lets a pip-installed CLI
              pick up a ``config.json`` next to where the user runs it.
        """
        if path is not None:
            path = Path(path)
            if path.exists():
                logger.info("Loading default config from %s", path)
                return cls.from_json(path)
        else:
            candidates = (
                Path.cwd() / "config.json",
                Path(__file__).resolve().parent.parent / "config.json",
            )
            for candidate in candidates:
                if candidate.exists():
                    logger.info("Loading default config from %s", candidate)
                    return cls.from_json(candidate)
            path = candidates[0]
        logger.info("Default config '%s' not found; using built-in defaults.", path)
        return cls()

    @classmethod
    def from_json(cls, config_path: str | Path) -> "PipelineConfig":
        with open(config_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        # Convert string paths back to Path objects
        for key in ("input_dir", "output_dir"):
            if key in data:
                data[key] = Path(data[key])
        # Be defensive: silently accepting unknown keys via cls(**data) would
        # raise a TypeError and abort the whole run over a stray/renamed field.
        # Drop unknowns (with a warning) so an old or hand-edited config.json
        # keeps loading; missing keys just fall back to the dataclass defaults.
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            logger.warning(
                "Ignoring %d unknown config key(s): %s",
                len(unknown), ", ".join(sorted(unknown)),
            )
            data = {k: v for k, v in data.items() if k in known}
        return cls(**data)

    def to_json(self, config_path: str | Path) -> None:
        data = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in self.__dict__.items()
        }
        with open(config_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        logger.info("Config saved to %s", config_path)
