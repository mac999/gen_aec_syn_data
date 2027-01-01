"""
Main pipeline orchestrator.

Scans the input/ directory for PDF and IFC files, routes each file to the
appropriate engine, and writes sLLM / VLM JSONL datasets to output/.

Usage (from Python)
-------------------
    from gen_aec_syn_data import AECPipeline, PipelineConfig

    cfg = PipelineConfig()
    pipeline = AECPipeline(cfg)
    pipeline.run()
"""
from __future__ import annotations

import logging
from collections import Counter
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .config import PipelineConfig
from .ifc_processor import IFCProcessor
from .llm_client import (HOSTED, LLMClient, active_steps, log_estimate,
                         missing_keys, step_backend)
from .pdf_extractor import PDFExtractor
from .doc_routing import classify, extract_provenance, match_rule
from .routing_classifier import EmbeddingRouter
from .dpo_engine import DPOEngine
from .sllm_dapt_engine import SLLM_DAPT_Engine
from .rag_engine import RAGEngine
from .rlvr_engine import RLVREngine
from .sllm_sft_engine import SLLM_SFT_Engine
from .star_engine import STaREngine
from .vlm_engine import VLMEngine

logger = logging.getLogger("AEC_Pipeline.pipeline")


class AECPipeline:
    """
    Top-level orchestrator that wires together PDF, IFC, sLLM, and VLM engines.
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._holdout_cache: Optional[set] = None
        self._holdout_skipped = 0
        # Shared by every engine, so token usage adds up in one place.
        self.llm = LLMClient(config)
        self.pdf_extractor = PDFExtractor(config)
        self.ifc_processor = IFCProcessor(config)
        self.sllm_sft_engine = SLLM_SFT_Engine(config, self.llm)
        self.sllm_dapt_engine = SLLM_DAPT_Engine(config, self.llm)
        self.vlm_engine = VLMEngine(config, self.llm)
        self.dpo_engine = DPOEngine(config)
        self.rag_engine = RAGEngine(config)
        self.star_engine = STaREngine(config)
        self.rlvr_engine = RLVREngine(config)
        self.routing_classifier = EmbeddingRouter(config, self.llm)

    def run(
        self,
        pdf_files: Optional[List[Path]] = None,
        ifc_files: Optional[List[Path]] = None,
        only_new: bool = False,
    ) -> None:
        """
        Run the full pipeline.

        Parameters
        ----------
        pdf_files : explicit list of PDF paths
        ifc_files : explicit list of IFC paths
        only_new  : skip inputs whose dataset JSONL already exists in the
                    output tree

        With neither given, input/ is scanned for both. Give either one and only
        the named files are processed.
        """
        logger.info("=" * 60)
        logger.info("AEC Synthetic Dataset Generation Pipeline — START")
        logger.info("=" * 60)

        self._holdout_cache = None
        self._holdout_skipped = 0
        self.config.ensure_output_dirs()

        # Discover input files. Naming files on either flag means the run is
        # meant for those files only — scanning input/ for the other type as
        # well turns "--ifc model.ifc" into a run over every PDF sitting there.
        explicit = pdf_files is not None or ifc_files is not None
        pdfs = pdf_files or ([] if explicit else
                             [f for ext in self.config.input_extensions
                              for f in self._discover(self.config.input_dir, ext)])
        ifcs = ifc_files or ([] if explicit else self._discover(self.config.input_dir, ".ifc"))

        logger.info("Found %d document(s) and %d IFC file(s) in %s",
                    len(pdfs), len(ifcs), self.config.input_dir)

        if only_new:
            n_pdf, n_ifc = len(pdfs), len(ifcs)
            pdfs = [p for p in pdfs if not self._has_output(p, "pdf")]
            ifcs = [p for p in ifcs if not self._has_output(p, "ifc")]
            logger.info(
                "--only-new: skipped %d PDF(s) and %d IFC(s) with existing "
                "outputs — %d PDF(s) and %d IFC(s) left to process",
                n_pdf - len(pdfs), n_ifc - len(ifcs), len(pdfs), len(ifcs),
            )

        if not pdfs and not ifcs:
            logger.warning(
                "No input files found in '%s'. "
                "Place PDF, HWPX, HWP or IFC files there and re-run.",
                self.config.input_dir,
            )
            return

        # A missing key would otherwise surface only after extraction, or
        # after hours of image synthesis on the VLM side.
        steps = active_steps(self.config, len(pdfs), len(ifcs))
        missing = missing_keys(self.config, steps)
        if missing:
            raise RuntimeError(" ".join(missing))
        if any(step_backend(self.config, s) in HOSTED for s in steps):
            log_estimate(self.config, len(pdfs), len(ifcs),
                         self.supervised_count(pdfs))

        started = datetime.now().isoformat(timespec="seconds")
        try:
            self._run_files(pdfs, ifcs)
        finally:
            # Also after an interrupted run: the tokens are spent either way.
            self.llm.log_usage()
            self.llm.save_usage(self.config.output_dir / "llm_usage.json", started)

    def supervised_count(self, pdfs: List[Path]) -> int:
        """How many of *pdfs* are not benchmark holdout documents."""
        keys = self._holdout_keys()
        return sum(self._holdout_key_for(p) not in keys for p in pdfs)

    def _run_files(self, pdfs: List[Path], ifcs: List[Path]) -> None:
        # ── sLLM branch (PDF → JSONL) ──────────────────────────────────
        sft_total = 0
        for pdf_path in pdfs:
            sft_total += self._process_pdf(pdf_path)
            self._stop_if_unusable("sft", pdf_path)

        if pdfs:
            logger.info(
                "sLLM synthesis complete (mode=%s). Total records: %d — outputs under %s",
                self.config.dataset_mode, sft_total, self.config.output_dir,
            )

        # ── VLM branch (IFC → renders → JSONL) ─────────────────────────
        vlm_total = 0
        for ifc_path in ifcs:
            vlm_total += self._process_ifc(ifc_path)
            self._stop_if_unusable("vlm", ifc_path)

        if ifcs:
            logger.info(
                "VLM synthesis complete. Total samples: %d — outputs under %s",
                vlm_total, self.config.output_dir,
            )

        logger.info("=" * 60)
        logger.info("Pipeline finished. sLLM=%d  VLM=%d", sft_total, vlm_total)
        if self._holdout_skipped:
            logger.info("Holdout filter withheld SFT/STaR/DPO/RLVR for %d "
                        "document(s)", self._holdout_skipped)
        logger.info("=" * 60)

    def _stop_if_unusable(self, step: str, path: Path) -> None:
        """Abort once the API has rejected the key or run out of quota.

        Every later file would come out empty, and --only-new would then treat
        those files as done.
        """
        reason = self.llm.unusable(step_backend(self.config, step))
        if reason:
            raise RuntimeError(
                f"{reason}. Stopped at '{path.name}', whose output may be "
                "incomplete: delete its folder before re-running with --only-new.")

    def _process_pdf(self, pdf_path: Path) -> int:
        logger.info("[PDF] Processing: %s", pdf_path.name)
        try:
            chunks = self.pdf_extractor.extract_chunks(pdf_path)
        except Exception as exc:
            logger.error("[PDF] Extraction failed for '%s': %s", pdf_path.name, exc)
            return 0

        if not chunks:
            logger.warning("[PDF] No usable chunks extracted from '%s'", pdf_path.name)
            return 0

        mode = self.config.dataset_mode
        want_sft = mode in ("sft", "both", "dpo", "star", "rlvr", "all")
        want_dapt = mode in ("dapt", "both", "all")
        if self.config.llm_backend == "none":
            want_sft = False
        want_dpo = mode in ("dpo", "all")
        want_star = mode in ("star", "all")
        want_rlvr = mode in ("rlvr", "all")

        # A benchmark-held-out document must not contribute training rows.
        # Its chunks still reach DAPT and the retrieval corpus (the open-book
        # track needs them there); only the supervised rows are withheld.
        if self._holdout_key_for(pdf_path) in self._holdout_keys():
            if want_sft or want_dpo or want_star or want_rlvr:
                self._holdout_skipped += 1
                logger.info("[PDF] '%s' is benchmark holdout — skipping "
                            "SFT/STaR/DPO/RLVR generation", pdf_path.stem)
            want_sft = want_dpo = want_star = want_rlvr = False

        # Routing decides whether this document trains, gets indexed, or both.
        # Amended regulations memorised into weights go stale; the same text in
        # a retrieval corpus is replaced by one reindex.
        # A declared rule wins over the scorer: corpus_routes is how a user
        # states "these files are this use case", which is knowledge the
        # scoring heuristics cannot recover from the text.
        # Content label for rules that ask for one. Computed from the opening
        # chunk, which is where a document states what it is; skipped
        # entirely when no rule uses embed_label so the cost is not paid for
        # a purely path-based config.
        verdict = None
        routes = getattr(self.config, "corpus_routes", None) or []
        if any("embed_label" in (r.get("when") or {})
               for r in routes if isinstance(r, dict)):
            verdict = self.routing_classifier.label(
                chunks[0].text if chunks else "")
        decision = match_rule(pdf_path, routes,
                              verdict.label if verdict and verdict.label else None,
                              verdict.margin if verdict else 0.0)
        if decision is None:
            decision = self._scored_decision(pdf_path, chunks)

        # One decision per chunk. With routing_scope "document" they are all
        # the document's; with "chunk" a content rule is tried on each chunk's
        # own label, so a form attached behind a regulation can go to the
        # index alone while the clauses in front of it still train.
        by_chunk = self._chunk_decisions(pdf_path, chunks, routes, decision)

        def part(corpus: str) -> List:
            return [c for c in chunks if by_chunk[c.chunk_index].emits(corpus)]

        def rows_for(corpus: str, rows: List[dict]) -> List[dict]:
            # A row with no chunk index cannot be placed; it follows the
            # document's decision.
            return [r for r in rows
                    if by_chunk.get(r.get("chunk_index"), decision).emits(corpus)]

        # The decision names the corpora directly; no route string is
        # translated into flags here any more, so a rule emitting, say, DAPT
        # and RAG but not SFT is expressible.
        want_sft = want_sft and bool(part("sft"))
        want_dapt = want_dapt and bool(part("dapt"))
        want_dpo = want_dpo and bool(part("dpo"))
        want_star = want_star and bool(part("star"))
        want_rlvr = want_rlvr and bool(part("rlvr"))
        logger.info("[PDF] route=%s score=%.1f %s",
                    decision.route, decision.score, decision.signals)
        routes_used = Counter(d.route for d in by_chunk.values())
        if len(routes_used) > 1:
            logger.info("[PDF] chunk routes: %s", ", ".join(
                f"{name}={n}" for name, n in routes_used.most_common()))
        logger.info(
            "[PDF] %d chunks extracted — starting sLLM synthesis (mode=%s)",
            len(chunks), mode,
        )

        stem = pdf_path.stem
        subdir = self.config.relative_subdir(pdf_path)
        self.sllm_sft_engine.samples = []
        self.sllm_sft_engine.current_source_date = self._year_from_name(stem)
        count = 0
        if want_sft:
            try:
                self.sllm_sft_engine.set_output_dir(
                    self.config.file_output_dir(stem, "sft", subdir))
                count += self.sllm_sft_engine.process_chunks(part("sft"))
                logger.info("[PDF] SFT → %s", self.sllm_sft_engine.jsonl_path)
            except Exception as exc:
                logger.error("[PDF] SFT engine error for '%s': %s", pdf_path.name, exc)

        if want_dapt:
            try:
                self.sllm_dapt_engine.set_output_dir(
                    self.config.file_output_dir(stem, "dapt", subdir))
                doc_meta = {"source_name": pdf_path.name}
                # A year in the file name (e.g. "…매뉴얼(2024).pdf") is more
                # reliable than what the model infers from the opening pages,
                # where the edition year is often not spelled out. doc_meta
                # takes precedence over inference, so this pins source_date.
                year = self._year_from_name(pdf_path.stem)
                if year:
                    doc_meta["source_date"] = year
                count += self.sllm_dapt_engine.process_chunks(
                    part("dapt"), doc_meta=doc_meta
                )
                logger.info("[PDF] DAPT → %s", self.sllm_dapt_engine.jsonl_path)
            except Exception as exc:
                logger.error("[PDF] DAPT engine error for '%s': %s", pdf_path.name, exc)

        rag_chunks = part("rag")
        if rag_chunks:
            try:
                self.rag_engine.set_output_dir(
                    self.config.file_output_dir(stem, "rag", subdir))
                provenance = extract_provenance(
                    pdf_path, chunks[0].text if chunks else "")
                # Each record carries the decision that sent it here, so the
                # chunks are written one route at a time.
                groups: dict = {}
                for c in rag_chunks:
                    groups.setdefault(id(by_chunk[c.chunk_index]), []).append(c)
                for group in groups.values():
                    count += self.rag_engine.process_chunks(
                        group, provenance,
                        by_chunk[group[0].chunk_index].as_metadata())
                logger.info("[PDF] RAG -> %s", self.rag_engine.jsonl_path)
            except Exception as exc:
                logger.error("[PDF] RAG engine error for '%s': %s", pdf_path.name, exc)

        sft_dicts = [s.to_jsonl_dict() for s in self.sllm_sft_engine.samples]
        chunk_text = {c.chunk_index: c.text for c in chunks}

        if want_star and sft_dicts:
            try:
                self.star_engine.set_output_dir(
                    self.config.file_output_dir(stem, "star", subdir))
                count += self.star_engine.filter_samples(
                    rows_for("star", sft_dicts), chunk_text)
                logger.info("[PDF] STaR -> %s", self.star_engine.jsonl_path)
            except Exception as exc:
                logger.error("[PDF] STaR engine error for '%s': %s", pdf_path.name, exc)

        if want_rlvr and sft_dicts:
            try:
                self.rlvr_engine.set_output_dir(
                    self.config.file_output_dir(stem, "rlvr", subdir))
                count += self.rlvr_engine.export(
                    rows_for("rlvr", sft_dicts), chunk_text)
                logger.info("[PDF] RLVR -> %s", self.rlvr_engine.jsonl_path)
            except Exception as exc:
                logger.error("[PDF] RLVR engine error for '%s': %s", pdf_path.name, exc)

        if want_dpo and self.sllm_sft_engine.samples:
            try:
                # Pairs are built from verified rows only: a chosen answer
                # that failed verification teaches a preference for the
                # fabrication DPO exists to punish. With STaR in the run its
                # survivors are used; otherwise the same checks run inline.
                if want_star:
                    dpo_source = self.star_engine.kept_records
                else:
                    from .verifiers import checks_for as _cf, verify as _v
                    dpo_source = []
                    for s_ in sft_dicts:
                        a = ((s_.get("output") or {}).get("answer") or "").strip()
                        idx = ((s_.get("input") or {}).get("metadata")
                               or {}).get("chunk_index")
                        src = chunk_text.get(idx) or "\n".join(chunk_text.values())
                        tt = s_.get("task_type", "")
                        if a and _v(a, src, tt, _cf(
                                tt, self.config.star_task_verifiers)
                                ).score >= self.config.star_min_score:
                            dpo_source.append(s_)
                self.dpo_engine.set_output_dir(
                    self.config.file_output_dir(stem, "dpo", subdir))
                count += self.dpo_engine.build_pairs(rows_for("dpo", dpo_source))
                logger.info("[PDF] DPO -> %s", self.dpo_engine.jsonl_path)
            except Exception as exc:
                logger.error("[PDF] DPO engine error for '%s': %s", pdf_path.name, exc)

        logger.info("[PDF] Done '%s' — %d records generated", pdf_path.name, count)
        return count

    def _scored_decision(self, path: Path, chunks):
        """The route when no corpus_routes rule matched."""
        setting = self.config.doc_routing
        if setting == "auto":
            return classify(path, chunks[0].text if chunks else "",
                            self.config.routing_threshold,
                            self.config.routing_both_margin,
                            self.config.routing_signals)
        decision = classify(path)
        decision.route = setting if setting in ("train", "retrieve", "both") else "train"
        return decision

    def _chunk_decisions(self, path: Path, chunks, routes, decision) -> dict:
        """Map chunk_index to the RouteDecision that chunk follows."""
        by_chunk = {c.chunk_index: decision for c in chunks}
        if getattr(self.config, "routing_scope", "document") != "chunk":
            return by_chunk
        labelled = any("embed_label" in (r.get("when") or {})
                       for r in routes if isinstance(r, dict))
        if not labelled:
            # Path rules and the scorer read the file, not the chunk: every
            # chunk would get the same answer the document already has.
            return by_chunk
        # A chunk no content rule claims follows what the file alone says.
        # The document's own decision is not used for that: it may rest on
        # the label of the opening chunk, which the other chunks do not share.
        base = (match_rule(path, routes) or self._scored_decision(path, chunks))
        by_chunk = {c.chunk_index: base for c in chunks}
        # Chunks sharing a rule share one decision object, which is what the
        # retrieval writer groups on.
        shared: dict = {}
        for chunk in chunks:
            verdict = self.routing_classifier.label(chunk.text)
            own = match_rule(path, routes,
                             verdict.label if verdict and verdict.label else None,
                             verdict.margin if verdict else 0.0)
            if own is not None:
                by_chunk[chunk.chunk_index] = shared.setdefault(own.route, own)
        return by_chunk

    def _holdout_keys(self) -> set:
        """Documents the configured kcbench holdout file names.

        Keys are "<category>/<stem>", matching the manifest's generated_dir,
        because file names repeat across categories: the v0.5.3 manifest has
        three such names, and matching on the name alone would additionally
        withhold 13 documents the benchmark never held out — silently
        shrinking the training set and making the loss invisible.
        """
        if self._holdout_cache is not None:
            return self._holdout_cache
        keys: set = set()
        hf = getattr(self.config, "holdout_file", "") or ""
        if hf:
            try:
                import json as _json
                data = _json.loads(Path(hf).read_text(encoding="utf-8"))
                for doc in data.get("pdf_documents", []) or []:
                    name = str(doc.get("generated_dir", "")).strip()
                    if name:
                        keys.add(name.replace("\\", "/").strip("/"))
                logger.info("Holdout filter active: %d document(s) from %s",
                            len(keys), hf)
            except (OSError, ValueError) as exc:
                # A configured-but-unreadable holdout file must not silently
                # produce a contaminated dataset.
                raise RuntimeError(f"holdout_file set but unreadable: {hf}: {exc}")
        self._holdout_cache = keys
        return keys

    def _holdout_key_for(self, path: Path) -> str:
        """The manifest key a document would appear under."""
        sub = self.config.relative_subdir(path)
        return f"{Path(sub).as_posix()}/{path.stem}" if sub else path.stem

    def _process_ifc(self, ifc_path: Path) -> int:
        logger.info("[IFC] Processing: %s", ifc_path.name)

        # Per-file output: output/<stem>_vlm/{images/..., vlm_training_data.jsonl},
        # under the model's own folder when it came from inside input_dir.
        vlm_dir = self.config.file_output_dir(
            ifc_path.stem, "vlm", self.config.relative_subdir(ifc_path))
        self.vlm_engine.set_output_dir(vlm_dir)

        try:
            elements, render_paths, depth_paths, render_meta = (
                self.ifc_processor.process(
                    ifc_path,
                    render_dir=self.vlm_engine.bim_render_dir,
                    depth_dir=self.vlm_engine.depth_map_dir,
                ))
        except Exception as exc:
            logger.error("[IFC] Processing failed for '%s': %s", ifc_path.name, exc)
            return 0

        if not render_paths:
            logger.warning("[IFC] No renders produced for '%s'", ifc_path.name)
            return 0

        logger.info(
            "[IFC] %d element(s), %d render(s) — starting VLM synthesis",
            len(elements), len(render_paths),
        )

        project_type = self._infer_project_type(ifc_path.stem)
        trade_type = self._infer_trade_type(elements)

        try:
            count = self.vlm_engine.process_renders(
                render_paths=render_paths,
                elements=elements,
                model_id=ifc_path.stem,
                project_type=project_type,
                trade_type=trade_type,
                depth_paths=depth_paths,
                render_meta=render_meta,
            )
        except Exception as exc:
            logger.error("[IFC] VLM engine error for '%s': %s", ifc_path.name, exc)
            return 0

        logger.info(
            "[IFC] Done '%s' — %d samples → %s",
            ifc_path.name, count, self.vlm_engine.jsonl_path,
        )
        return count

    def _has_output(self, path: Path, kind: str) -> bool:
        """
        True when *path* already has a non-empty dataset file under output_dir.

        The JSONL writers append, so re-processing an input duplicates its
        records instead of replacing them — skipping here is what makes
        --only-new safe to re-run over a whole corpus. An input that produced
        nothing last time (e.g. an image-only PDF that yielded zero chunks)
        has no file, stays "new", and is retried.
        """
        out_dir = self.config.file_output_dir(
            path.stem, kind, self.config.relative_subdir(path))
        if kind == "ifc":
            names = ("vlm_training_data.jsonl",)
        elif self.config.dataset_mode == "sft":
            names = ("sllm_training_data.jsonl",)
        elif self.config.dataset_mode == "dapt":
            names = ("dapt_training_data.jsonl",)
        else:
            # mode "both": either file means a previous run covered this
            # input, and appending the missing half alone is not possible
            # without also duplicating the existing one.
            names = ("sllm_training_data.jsonl", "dapt_training_data.jsonl")
        return any(
            (out_dir / n).exists() and (out_dir / n).stat().st_size > 0
            for n in names
        )

    @staticmethod
    def _discover(directory: Path, suffix: str) -> List[Path]:
        if not directory.exists():
            return []
        return sorted(directory.glob(f"**/*{suffix}"))

    @staticmethod
    def _year_from_name(stem: str) -> str:
        """
        Return a plausible edition year from a file name, or "" if none.

        Prefers a parenthesised year — "매뉴얼(2024)" — over a bare one, then
        the latest 19xx/20xx found.
        """
        import re  # noqa: PLC0415

        paren = re.findall(r"[(\[](19|20)(\d{2})[)\]]", stem)
        if paren:
            return max(a + b for a, b in paren)
        loose = re.findall(r"(?:19|20)\d{2}", stem)
        return max(loose) if loose else ""

    @staticmethod
    def _infer_project_type(stem: str) -> str:
        stem_lower = stem.lower()
        if any(k in stem_lower for k in ("bridge", "교량", "bri")):
            return "교량"
        if any(k in stem_lower for k in ("tunnel", "터널", "tun")):
            return "터널"
        if any(k in stem_lower for k in ("road", "도로", "highway")):
            return "도로"
        return "건물"

    @staticmethod
    def _infer_trade_type(elements) -> str:
        type_names = [e.ifc_type for e in elements]
        if "IfcBridge" in type_names:
            return "강구조"
        if "IfcBeam" in type_names or "IfcColumn" in type_names:
            return "철근콘크리트"
        return "복합구조"
