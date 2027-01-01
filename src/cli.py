"""Command-line entry point for the AEC synthetic-dataset pipeline.

Installed as the ``aec-pipeline`` console script (see pyproject.toml). Also
runnable in-repo via ``python main.py`` (a thin shim that calls :func:`main`).
"""
from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Log messages contain Unicode (—, →, Korean). Force UTF-8 on the console so
# they don't crash the handler on code-page-limited terminals (e.g. cp949).
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(processName)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("AEC_Pipeline")


def _parse_args(defaults) -> argparse.Namespace:
    """Build the CLI; *defaults* (a PipelineConfig) seeds every default value."""
    parser = argparse.ArgumentParser(
        prog="aec-pipeline",
        description="AEC Synthetic Dataset Generation Pipeline for sLLM and VLM training. "
                    "Defaults are read from config.json.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── File targets ──────────────────────────────────────────────────────
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=defaults.input_dir,
        help="Directory to scan for PDF, HWPX, HWP and IFC files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=defaults.output_dir,
        help="Root directory for all generated outputs.",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        action="append",
        dest="pdfs",
        metavar="PDF_PATH",
        help="Explicit PDF file(s) to process (repeatable).",
    )
    parser.add_argument(
        "--hwpx", "--hwp",
        type=Path,
        action="append",
        dest="pdfs",
        metavar="HWP_PATH",
        help="Explicit HWPX or HWP file(s) to process (repeatable).",
    )
    parser.add_argument(
        "--ifc",
        type=Path,
        action="append",
        dest="ifcs",
        metavar="IFC_PATH",
        help="Explicit IFC file(s) to process (repeatable).",
    )

    # ── Dataset mode ──────────────────────────────────────────────────────
    parser.add_argument(
        "--dataset",
        default=defaults.dataset_mode,
        choices=["sft", "dapt", "both", "dpo", "star", "rlvr", "all"],
        help="Which sLLM dataset(s) to generate from PDFs: 'sft' (QA pairs), "
             "'dapt' (raw domain corpus, no LLM), 'both', 'dpo' (SFT plus "
             "preference pairs derived from it), 'star' (SFT filtered to "
             "generations that verify against their source), 'rlvr' (prompts "
             "paired with computable rewards), or 'all'.",
    )

    # ── LLM backend ───────────────────────────────────────────────────────
    parser.add_argument(
        "--backend",
        default=defaults.llm_backend,
        choices=["ollama", "llamaserver", "gemini", "anthropic", "openai", "none"],
        help="LLM backend for the text steps: 'ollama' or 'llamaserver' (local), "
             "'gemini', 'anthropic' or 'openai' (hosted, billed per token), or "
             "'none' (no QA generation).",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=defaults.llm_parallel,
        help="Concurrent worker threads. Match llama-server --parallel N.",
    )
    parser.add_argument(
        "--qa-per-chunk",
        type=int,
        default=defaults.qa_per_chunk,
        help="QA pairs to generate per chunk in a single LLM call.",
    )

    # ── Ollama / sLLM ─────────────────────────────────────────────────────
    parser.add_argument(
        "--model",
        default=defaults.ollama_model,
        help="Ollama model name.",
    )
    parser.add_argument(
        "--ollama-url",
        default=defaults.ollama_base_url,
        help="Ollama base URL.",
    )
    parser.add_argument(
        "--llama-server-url",
        default=defaults.llama_server_url,
        help="llama-server base URL (used when --backend=llamaserver).",
    )
    parser.add_argument(
        "--gemini-api-key",
        default=defaults.gemini_api_key,
        help="Google Gemini API key (used when --backend=gemini). "
             "Falls back to GEMINI_API_KEY env var / .env file.",
    )
    parser.add_argument(
        "--gemini-model",
        default=defaults.gemini_model,
        help="Gemini model name (used when --backend=gemini).",
    )
    parser.add_argument(
        "--anthropic-api-key",
        default=defaults.anthropic_api_key,
        help="Anthropic API key. Falls back to ANTHROPIC_API_KEY env var / .env file.",
    )
    parser.add_argument(
        "--anthropic-model",
        default=defaults.anthropic_model,
        help="Anthropic model name (used when a backend is 'anthropic').",
    )
    parser.add_argument(
        "--openai-api-key",
        default=defaults.openai_api_key,
        help="OpenAI API key. Falls back to OPENAI_API_KEY env var / .env file.",
    )
    parser.add_argument(
        "--openai-model",
        default=defaults.openai_model,
        help="OpenAI model name (used when a backend is 'openai').",
    )
    parser.add_argument(
        "--openai-base-url",
        default=defaults.openai_base_url,
        help="OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--vlm-backend",
        default=defaults.vlm_output_backend,
        choices=["ollama", "vlm", "gemini", "anthropic", "openai", "template", "none"],
        help="Backend that writes VLM answers; 'template' leaves them empty. "
             "Set separately from --backend.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=defaults.ollama_temperature,
        help="LLM sampling temperature.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=defaults.max_samples_per_doc,
        help="Maximum sLLM samples to generate per document.",
    )

    # ── Chunking ──────────────────────────────────────────────────────────
    parser.add_argument("--chunk-min", type=int, default=defaults.chunk_min_size, help="Min chunk size (chars).")
    parser.add_argument("--chunk-max", type=int, default=defaults.chunk_max_size, help="Max chunk size (chars).")
    parser.add_argument("--chunk-overlap", type=int, default=defaults.chunk_overlap, help="Chunk overlap (chars).")

    # ── ComfyUI ───────────────────────────────────────────────────────────
    parser.add_argument(
        "--comfyui-url",
        default=defaults.comfyui_url,
        help="ComfyUI API base URL.",
    )

    # ── IFC rendering ─────────────────────────────────────────────────────
    parser.add_argument(
        "--ifc-views",
        nargs="+",
        default=defaults.ifc_views,
        choices=["perspective", "top", "front", "side"],
        help="IFC views to render.",
    )
    parser.add_argument(
        "--render-size",
        type=int,
        default=defaults.ifc_render_width,
        help="Render resolution (square, pixels).",
    )

    # ── Config file ───────────────────────────────────────────────────────
    parser.add_argument(
        "-c", "--config",
        type=Path,
        metavar="JSON_PATH",
        help="Load configuration from a JSON file. Replaces config.json as the base; explicit CLI flags still win over it.",
    )
    parser.add_argument(
        "--save-config",
        type=Path,
        metavar="JSON_PATH",
        help="Save the resolved configuration to a JSON file and exit.",
    )

    # ── Webview ───────────────────────────────────────────────────────────
    parser.add_argument(
        "--webview",
        action="store_true",
        help="Start the local web UI for reviewing the generated datasets "
             "(input tree, viewers, options, generation) instead of running the pipeline.",
    )
    parser.add_argument(
        "--webview-host",
        default="127.0.0.1",
        help="Interface the webview binds to.",
    )
    parser.add_argument(
        "--webview-port",
        type=int,
        default=8050,
        help="Port the webview listens on.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a browser window when the webview starts.",
    )

    # ── Misc ──────────────────────────────────────────────────────────────
    parser.add_argument(
        "--star-min-score",
        type=float,
        default=defaults.star_min_score,
        help="Verification score a sample must reach to be kept by STaR "
             "(0.0-1.0; 1.0 requires every check to pass).",
    )
    parser.add_argument(
        "--doc-routing",
        default=defaults.doc_routing,
        choices=["train", "retrieve", "both", "auto"],
        help="Where documents go: 'train' (all to SFT/DAPT), 'retrieve' (all to "
             "the RAG corpus), 'both', or 'auto' (score each document — amended "
             "regulations and forms are routed to retrieval).",
    )
    parser.add_argument(
        "--routing-scope",
        default=defaults.routing_scope,
        choices=["document", "chunk"],
        help="What a content rule (corpus_routes embed_label) is judged on: "
             "the document's opening chunk, or every chunk separately.",
    )
    parser.add_argument(
        "--sft-task-set",
        default=defaults.sft_task_set,
        metavar="NAME",
        help="Named group of SFT tasks to run, e.g. uc1_safety "
             "(built in or from sft_task_sets; empty = all configured tasks).",
    )
    parser.add_argument(
        "--sft-tasks",
        default="",
        metavar="NAMES",
        help="Comma-separated subset of the configured SFT task names, or of "
             "the chosen --sft-task-set "
             "(default: all configured tasks).",
    )
    parser.add_argument(
        "--raft-distractors",
        type=int,
        default=defaults.raft_distractors,
        help="Passages added beside the answering one in raft-mode prompts.",
    )
    parser.add_argument(
        "--dpo-rejections",
        default="",
        metavar="KINDS",
        help="Comma-separated DPO rejection kinds: unsupported, fabricated, "
             "overreach (default: all three).",
    )
    parser.add_argument(
        "--reuse-images",
        action="store_true",
        default=None,
        help="Reuse renders, depth maps and site photographs already on disk "
             "instead of regenerating them. Text datasets are still rebuilt, "
             "so a rerun costs minutes rather than the days the diffusion "
             "stage takes.",
    )
    parser.add_argument(
        "--only-new",
        action="store_true",
        help="Process only input files with no dataset JSONL in the output tree yet. "
             "The writers append, so re-running without this duplicates records.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover input files and print config, but do not run the pipeline.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )

    return parser.parse_args()


def _build_config(args: argparse.Namespace, base):
    """Apply CLI overrides on top of *base* (loaded from config.json)."""
    from .config import PipelineConfig  # local import to keep startup fast

    # The parser's defaults were filled from config.json, so a flag value
    # equal to that default means "the user did not pass it". Keep that
    # snapshot before any replacement: with --config, assigning the defaults
    # back verbatim silently reverted every CLI-exposed field of the loaded
    # file to its config.json value — a v054 run would have written into the
    # v053 output directory because config.json still pointed there.
    config_json_base = base
    if args.config:
        logger.info("Loading config from %s", args.config)
        # The file replaces config.json as the base, not the command line.
        base = PipelineConfig.from_json(args.config)

    cfg = base

    def _apply(field: str, value) -> None:
        """Set *field* unless it is just the config.json default echoing back."""
        if args.config and value == getattr(config_json_base, field):
            return
        setattr(cfg, field, value)

    _apply("input_dir", args.input_dir)
    _apply("output_dir", args.output_dir)
    _apply("dataset_mode", args.dataset)
    _apply("llm_backend", args.backend)
    _apply("llm_parallel", args.parallel)
    _apply("qa_per_chunk", args.qa_per_chunk)
    _apply("ollama_model", args.model)
    _apply("ollama_base_url", args.ollama_url)
    _apply("llama_server_url", args.llama_server_url)
    _apply("gemini_api_key", args.gemini_api_key)
    _apply("gemini_model", args.gemini_model)
    _apply("anthropic_api_key", args.anthropic_api_key)
    _apply("anthropic_model", args.anthropic_model)
    _apply("openai_api_key", args.openai_api_key)
    _apply("openai_model", args.openai_model)
    _apply("openai_base_url", args.openai_base_url)
    _apply("vlm_output_backend", args.vlm_backend)
    _apply("sft_task_set", args.sft_task_set)
    _apply("ollama_temperature", args.temperature)
    _apply("max_samples_per_doc", args.max_samples)
    _apply("chunk_min_size", args.chunk_min)
    _apply("chunk_max_size", args.chunk_max)
    _apply("chunk_overlap", args.chunk_overlap)
    _apply("comfyui_url", args.comfyui_url)
    _apply("ifc_views", args.ifc_views)
    _apply("ifc_render_width", args.render_size)
    _apply("ifc_render_height", args.render_size)
    _apply("raft_distractors", args.raft_distractors)
    _apply("doc_routing", args.doc_routing)
    _apply("routing_scope", args.routing_scope)
    _apply("star_min_score", args.star_min_score)
    if args.reuse_images is not None:
        cfg.reuse_images = args.reuse_images
    if args.dpo_rejections:
        cfg.dpo_rejection_kinds = [k.strip() for k in args.dpo_rejections.split(",") if k.strip()]
    if args.sft_tasks:
        from .sft_tasks import resolve_tasks  # noqa: PLC0415
        wanted = {n.strip() for n in args.sft_tasks.split(",") if n.strip()}
        chosen = [t for t in resolve_tasks(cfg) if t.name in wanted]
        if not chosen:
            raise SystemExit(f"--sft-tasks matched no task: {sorted(wanted)}")
        cfg.sft_tasks = [{"name": t.name, "retrieval": t.retrieval,
                          "template": t.template, "weight": t.weight,
                          "model": t.model, "verifiers": list(t.verifiers)}
                         for t in chosen]
        cfg.sft_task_set = ""  # already applied above
    cfg.__post_init__()  # re-normalise Path fields after override
    return cfg


def main() -> int:
    from .config import PipelineConfig  # local import to keep startup fast

    base = PipelineConfig.load_default()
    args = _parse_args(base)

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    cfg = _build_config(args, base)

    if args.save_config:
        cfg.to_json(args.save_config)
        logger.info("Config saved. Exiting.")
        return 0

    if args.webview:
        from .config import default_config_path  # noqa: PLC0415
        from .webview import run_webview         # noqa: PLC0415

        return run_webview(
            cfg,
            host=args.webview_host,
            port=args.webview_port,
            open_browser=not args.no_browser,
            config_path=args.config or default_config_path(),
            project_root=Path(__file__).resolve().parent.parent,
        )

    if args.dry_run:
        from .llm_client import (  # noqa: PLC0415
            active_steps, backend_model, log_estimate, missing_keys)
        from .pipeline import AECPipeline       # noqa: PLC0415
        from .sft_tasks import resolve_tasks    # noqa: PLC0415

        logger.info("=== DRY RUN ===")
        logger.info("Input dir   : %s", cfg.input_dir)
        logger.info("Output dir  : %s", cfg.output_dir)
        logger.info("Dataset mode: %s", cfg.dataset_mode)
        logger.info("LLM backend : %s", cfg.llm_backend)
        logger.info("LLM model   : %s", backend_model(cfg, cfg.llm_backend) or "-")
        logger.info("SFT tasks   : %s%s", ", ".join(t.name for t in resolve_tasks(cfg)),
                    f" (set {cfg.sft_task_set})" if cfg.sft_task_set else "")
        logger.info("VLM backend : %s", cfg.vlm_output_backend)
        logger.info("ComfyUI URL : %s", cfg.comfyui_url)

        # the same extensions the pipeline will discover, not .pdf alone --
        # a dry run that reports zero documents for a corpus the real run
        # would read is worse than no dry run
        # Files named on the command line replace the scan, as in a real run.
        explicit = bool(args.pdfs or args.ifcs)
        scan = cfg.input_dir.exists() and not explicit
        pdfs = sorted(f for ext in cfg.input_extensions
                      for f in cfg.input_dir.glob("**/*%s" % ext)) \
            if scan else list(args.pdfs or [])
        ifcs = sorted(cfg.input_dir.glob("**/*.ifc")) if scan else list(args.ifcs or [])

        logger.info("Document files   : %d", len(pdfs))
        for p in pdfs:
            logger.info("  %s", p)
        logger.info("IFC files found  : %d", len(ifcs))
        for p in ifcs:
            logger.info("  %s", p)
        log_estimate(cfg, len(pdfs), len(ifcs),
                     AECPipeline(cfg).supervised_count(pdfs))
        for message in missing_keys(cfg, active_steps(cfg, len(pdfs), len(ifcs))):
            logger.warning(message)
        return 0

    # ── Full pipeline run ────────────────────────────────────────────────
    from .pipeline import AECPipeline  # deferred import

    pipeline = AECPipeline(cfg)
    try:
        pipeline.run(
            pdf_files=args.pdfs or None,
            ifc_files=args.ifcs or None,
            only_new=args.only_new,
        )
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
