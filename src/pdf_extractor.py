from __future__ import annotations
import logging
import functools
import re
from pathlib import Path
from typing import Iterator, List

from .config import PipelineConfig
from .schemas import DocumentChunk

logger = logging.getLogger("AEC_Pipeline.pdf_extractor")

# Dot/middle-dot leaders used by Korean tables of contents.
_LEADER_RE = re.compile(r"[.·․‥…]{4,}")
# A line holding nothing but a page number, possibly bracketed.
_PAGE_ONLY_RE = re.compile(r"^[\s\-–—()\[\]]*\d{1,4}[\s\-–—()\[\]]*$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
# A line ending like this closed a thought, so the break after it is real even
# if the line happens to reach the margin. Korean sentences end in 다/음/함 as
# often as in a full stop, and legal text ends clauses on 」 > ] ) : ; too.
_SENTENCE_END_RE = re.compile(r"(?:[.!?:;。」』〉>\]]|[다음함])\s*$")
_HANGUL_RE = re.compile(r"[가-힣]")


def normalise_pdf_text(text: str) -> str:
    """
    Clean one page of PyMuPDF output before it reaches the chunker.

    The important case is vertically-set text: PyMuPDF emits a title like
    "국토교통부" as five separate one-character lines, which the chunker then
    carries verbatim into both the DAPT corpus and the LLM prompt. Runs of
    single-character lines are folded back into one line.
    """
    text = _CTRL_RE.sub("", text.replace(" ", " "))

    # Shadowed glyphs: outlined or drop-shadowed headings extract each
    # character twice ("2년" -> "22년", "안전" -> "안안전전"), and the doubled
    # token then defeats the numbers check and poisons DAPT verbatim. A line
    # is folded only when most of it is doubled pairs — prose that merely
    # contains a legitimate repeat ("1100년", "가가호호") stays untouched,
    # because the rest of the line is normal text.
    def _fold_shadow_line(line: str) -> str:
        pairs = re.findall(r"(.)\1", line)
        dense = sum(1 for c in line if not c.isspace())
        if dense >= 6 and (2 * len(pairs)) / dense >= 0.6:
            return re.sub(r"(.)\1", r"\1", line)
        return line

    text = "\n".join(_fold_shadow_line(l) for l in text.splitlines())

    out: List[str] = []
    run: List[str] = []

    def flush_run() -> None:
        if not run:
            return
        # 3+ consecutive single-character lines is vertical typesetting, not
        # prose; anything shorter is left alone so real short lines survive.
        out.append("".join(run) if len(run) >= 3 else "\n".join(run))
        run.clear()

    for raw_line in text.splitlines():
        line = _LEADER_RE.sub(" ", raw_line).strip()
        if not line or _PAGE_ONLY_RE.match(line):
            flush_run()
            out.append("")
            continue
        if len(line) == 1:
            run.append(line)
            continue
        flush_run()
        out.append(re.sub(r"[ \t]{2,}", " ", line))

    flush_run()
    cleaned = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


@functools.lru_cache(maxsize=8)
def _script_re(script: str):
    return re.compile("[%s]" % script)


_PROSE_RUN = re.compile(r"[^\W\d_]{2,}(?:\s+[^\W\d_]{2,})*", re.UNICODE)

# Print specifications that every official form carries in its footer
# ("210mm×297mm[백상지 80g/㎡]"). They are the only numbers on a blank form,
# which is why a chunk whose figures are all of this kind answers nothing.
_PRINT_SPEC = re.compile(
    r"\d{2,3}\s*mm\s*[×xX*]\s*\d{2,3}\s*mm"
    r"|\d+\s*g\s*/\s*(?:\u33a1|m2|\u339c)"
    r"|\ubc31\uc0c1\uc9c0|\uc911\uc9c8\uc9c0|\ubcf4\uc874\uc6a9\uc9c0", re.I)
# Any figure that carries meaning, and any clause reference.
_MEANINGFUL = re.compile(
    r"(?<!\uc81c)(?<![0-9.])\d+(?:\.\d+)?\s*"
    r"(?:mm|cm|m|km|%|kg|t|\ud1a4|MPa|N|kN|\u2103|\ubd84|\uc2dc\uac04|\uc77c|"
    r"\uac1c\uc6d4|\ub144|\ubc30|\ud68c|\uba85|\uac1c|\uc778)"
    r"|\uc81c\s*\d+\s*\uc870|\d+(?:\.\d+){1,3}")


def is_blank_form(text: str) -> bool:
    """Whether *text* is an empty form: field labels and a print footer.

    The footer is what gives it away. A blank form states its paper size and
    stock weight and nothing else measurable, so stripping those leaves no
    figure and no clause reference behind. A filled or cited form keeps the
    article it is issued under -- 61% of form chunks in the v0.5.3 corpus do,
    which is why the whole category must not be dropped -- and survives.
    """
    if not _PRINT_SPEC.search(text):
        return False
    return not _MEANINGFUL.search(_PRINT_SPEC.sub(" ", text))


def is_structural_junk(text: str, min_letter_ratio: float = 0.40,
                       min_prose_run: int = 4) -> bool:
    """Whether *text* is table residue rather than readable content.

    Two signals have to agree, which is what keeps real clauses out of the
    net. Measured on the v0.5.3 retrieval corpus, either signal alone flags
    legitimate text -- a Korean amendment comparison table is dense in
    brackets and repeats its own title, so symbol and uniqueness ratios
    condemn it -- while the conjunction selects only runs of bare numbers and
    material codes ("9.8 9.8 10.5 ... SM22C,SM25C"): 189 of 18,750 chunks,
    none of them prose.

    Both signals are script-independent: the letter ratio counts word
    characters that are not digits, and the prose run counts consecutive
    words of two or more such characters, so an English or Japanese corpus
    is judged the same way without new patterns.
    """
    if not text:
        return True
    letters = sum(1 for c in text if c.isalpha())
    if letters / max(len(text), 1) >= min_letter_ratio:
        return False
    longest = max((len(m.group(0).split()) for m in _PROSE_RUN.finditer(text)),
                  default=0)
    return longest < min_prose_run


def is_informative(text: str, min_hangul: int = 20,
                   script: str = "\uac00-\ud7a3") -> bool:
    """
    Reject chunks that carry no trainable prose.

    Table-of-contents fragments and page furniture survive chunking as strings
    of numbers and punctuation; they add noise to DAPT and make the SFT model
    invent questions no document can answer.

    The script to count is a setting. Counting Hangul alone rejected every
    chunk of an English corpus, which looked like a chunker failure and was a
    filter one.
    """
    if len(text) < 40:
        return False
    rx = _script_re(script)
    if len(rx.findall(text)) < min_hangul:
        return False
    dense = sum(c.isalnum() or rx.match(c) is not None for c in text)
    return dense / max(len(text), 1) >= 0.5


class PDFExtractor:
    """Extracts and chunks text from a PDF file using PyMuPDF."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def extract_chunks(self, pdf_path: Path) -> List[DocumentChunk]:
        """
        Load *pdf_path* and return a list of DocumentChunk objects.

        Raises:
            ImportError: if PyMuPDF is not installed.
            FileNotFoundError: if the PDF file does not exist.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"document not found: {pdf_path}")

        doc_id = pdf_path.stem
        raw_pages: List[tuple[int, str]] = []  # (page_num, text)

        suffix = pdf_path.suffix.lower()
        if suffix in (".hwpx", ".hwp"):
            if suffix == ".hwpx":
                from .hwpx_extractor import read_hwpx as read  # noqa: PLC0415
            else:
                from .hwp_extractor import read_hwp as read  # noqa: PLC0415

            logger.info("Extracting text from %s: %s",
                        suffix[1:].upper(), pdf_path.name)
            for section_num, text in read(pdf_path):
                text = normalise_pdf_text(text)
                if text.strip():
                    raw_pages.append((section_num, text))
        elif suffix != ".pdf":
            # A text file is one page. Everything after this point -- joining,
            # chunking, the non-informative filter -- is the same as for a PDF.
            logger.info("Reading text document: %s", pdf_path.name)
            text = normalise_pdf_text(pdf_path.read_text(encoding="utf-8",
                                                         errors="replace"))
            if text.strip():
                raw_pages.append((1, text))
        else:
            try:
                import fitz  # PyMuPDF
            except ImportError as exc:
                raise ImportError(
                    "PyMuPDF is required: pip install PyMuPDF"
                ) from exc

            logger.info("Extracting text from PDF: %s", pdf_path.name)
            with fitz.open(str(pdf_path)) as doc:
                for page_num, page in enumerate(doc, start=1):
                    text = normalise_pdf_text(self._page_text(page))
                    if text.strip():
                        raw_pages.append((page_num, text))

        if not raw_pages and self.config.ocr_enabled and pdf_path.suffix.lower() == ".pdf":
            # Scanned PDF: no text layer at all. Rasterise and read the pages.
            # This runs only when the normal path found nothing, so the cost
            # falls on scanned files alone.
            raw_pages = self._ocr_pages(pdf_path)

        if not raw_pages:
            logger.warning("No text extracted from %s", pdf_path.name)
            return []

        full_text_with_pages = self._join_pages(raw_pages)
        chunks = list(self._chunk_text(doc_id, full_text_with_pages))

        min_run = getattr(self.config, "structural_min_prose_run", 0)
        min_letters = getattr(self.config, "structural_min_letter_ratio", 0.40)
        drop_blank = getattr(self.config, "drop_blank_forms", True)
        kept, junk, blank = [], 0, 0
        for c in chunks:
            if not is_informative(c.text, self.config.informative_min_chars,
                                  self.config.informative_script):
                continue
            if min_run and is_structural_junk(c.text, min_letters, min_run):
                junk += 1
                continue
            if drop_blank and is_blank_form(c.text):
                blank += 1
                continue
            kept.append(c)
        if len(kept) != len(chunks):
            logger.info(
                "Dropped %d chunk(s) from '%s' (%d non-informative, "
                "%d table residue, %d blank form)",
                len(chunks) - len(kept), pdf_path.name,
                len(chunks) - len(kept) - junk - blank, junk, blank,
            )
        # Renumber so chunk_index stays contiguous after filtering.
        for new_index, chunk in enumerate(kept):
            chunk.chunk_index = new_index

        logger.info("Created %d chunks from '%s'", len(kept), pdf_path.name)
        return kept

    def _page_text(self, page) -> str:
        """
        Page text with word spacing reconstructed from glyph positions.

        Korean government PDFs are typically produced by HWP, which positions
        every glyph individually and writes no space characters at all.
        ``get_text("text")`` therefore returns whole sentences glued together —
        "건축물에너지평가사시험과목및시험과목일부면제범위" — and so does
        ``get_text("words")``, which sees one 24-character word. On the corpus
        this was built against, 31% of DAPT records contained a run of 25+
        Hangul characters with no space in it.

        Character bounding boxes still carry the spacing: within a word the gap
        between glyphs is near zero (often slightly negative), while a word
        break is a fifth of a glyph width or more. Inserting a space wherever
        the gap exceeds ``space_gap_ratio`` of the median glyph width restores
        it. The threshold is a ratio, not an absolute, so it holds across font
        sizes on the same page.

        Falls back to plain text extraction when a page carries no character
        geometry (some generators emit spans without a ``chars`` array).
        """
        ratio = self.config.space_gap_ratio
        if ratio <= 0:
            return page.get_text("text")

        rendered: List[tuple[str, float]] = []   # (text, right edge)
        all_widths: List[float] = []
        saw_chars = False
        for block in page.get_text("rawdict").get("blocks", []):
            if block.get("type") != 0:        # 0 = text, 1 = image
                continue
            for line in block.get("lines", []):
                chars = [c for span in line.get("spans", [])
                         for c in span.get("chars", [])]
                if not chars:
                    continue
                saw_chars = True
                widths = sorted(c["bbox"][2] - c["bbox"][0]
                                for c in chars if c["c"].strip())
                if not widths:
                    continue
                median_width = widths[len(widths) // 2]
                all_widths.append(median_width)
                threshold = median_width * ratio
                buf = [chars[0]["c"]]
                for left, right in zip(chars, chars[1:]):
                    # Never double up on a space the PDF did provide.
                    if (left["c"] != " " and right["c"] != " "
                            and right["bbox"][0] - left["bbox"][2] > threshold):
                        buf.append(" ")
                    buf.append(right["c"])
                text = "".join(buf).rstrip()
                if text:
                    rendered.append((text, line["bbox"][2]))

        if not saw_chars:
            return page.get_text("text")
        return self._join_wrapped(rendered, all_widths)

    @staticmethod
    def _join_wrapped(rendered: List[tuple[str, float]],
                      widths: List[float]) -> str:
        """
        Undo PDF line wrapping so words are not split across newlines.

        A wrapped line is a visual artefact: the text ran out of column, not
        out of sentence. Left in, it splits words — "일부개\\n정", "실기\\n시험의",
        "경력\\n이" — which reaches the DAPT corpus verbatim and the LLM prompt
        as broken tokens. On the corpus this was built against, 99.4% of DAPT
        records contained at least one such split, 11,515 in total.

        A line that runs to the body's right margin is a wrap and is joined to
        the next line with no separator; a line that stops short ended by
        choice (a heading, a list item, the end of a sentence) and keeps its
        newline. Sentence-final punctuation overrides the geometry, since a
        sentence can happen to end flush with the margin.
        """
        if not rendered:
            return ""
        rights = sorted(r for _, r in rendered)
        # The 90th percentile is the body margin: headings and short list items
        # sit well inside it, and a stray wide line cannot drag it out.
        margin = rights[min(int(len(rights) * 0.9), len(rights) - 1)]
        glyph = sorted(widths)[len(widths) // 2] if widths else 0.0
        full_enough = margin - glyph

        out: List[str] = [rendered[0][0]]
        prev_full = rendered[0][1] >= full_enough
        for text, right in rendered[1:]:
            if prev_full and not _SENTENCE_END_RE.search(out[-1]):
                out[-1] += text
            else:
                out.append(text)
            prev_full = right >= full_enough
        return "\n".join(out)

    def _ocr_pages(self, pdf_path: Path) -> List[tuple[int, str]]:
        """
        Read a scanned PDF with EasyOCR and return (page_number, text) pairs.

        The output is shaped exactly like the normal extraction path, so
        chunking, filtering and both sLLM engines are unchanged — OCR only
        supplies the text that PyMuPDF could not.

        The reader is built once per process: EasyOCR loads detection and
        recognition models on first use, which is far more expensive than the
        pages themselves.
        """
        import fitz  # noqa: PLC0415

        try:
            reader = self._get_ocr_reader()
        except Exception as exc:
            logger.error("OCR unavailable for '%s': %s", pdf_path.name, exc)
            return []

        pages: List[tuple[int, str]] = []
        zoom = self.config.ocr_dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        with fitz.open(str(pdf_path)) as doc:
            total = doc.page_count
            limit = min(self.config.ocr_max_pages or total, total)
            if total > limit:
                logger.warning(
                    "OCR limited to the first %d of %d pages in '%s' "
                    "(ocr_max_pages)", limit, total, pdf_path.name,
                )
            logger.info("OCR: reading %d page(s) of '%s' at %d dpi",
                        limit, pdf_path.name, self.config.ocr_dpi)
            for page_num, page in enumerate(doc, start=1):
                if page_num > limit:
                    break
                try:
                    png = page.get_pixmap(matrix=matrix).tobytes("png")
                    lines = reader.readtext(png, detail=0, paragraph=True)
                except Exception as exc:
                    logger.warning("OCR failed on page %d of '%s': %s",
                                   page_num, pdf_path.name, exc)
                    continue
                text = normalise_pdf_text("\n".join(lines))
                if text.strip():
                    pages.append((page_num, text))

        logger.info("OCR: recovered text from %d/%d page(s) of '%s'",
                    len(pages), limit, pdf_path.name)
        return pages

    def _get_ocr_reader(self):
        """Lazily build and cache the EasyOCR reader."""
        reader = getattr(self, "_ocr_reader", None)
        if reader is None:
            import easyocr  # noqa: PLC0415
            langs = [l.strip() for l in self.config.ocr_languages.split(",") if l.strip()]
            logger.info("Initialising EasyOCR (languages=%s, gpu=%s)",
                        langs, self.config.ocr_use_gpu)
            reader = easyocr.Reader(langs, gpu=self.config.ocr_use_gpu, verbose=False)
            self._ocr_reader = reader
        return reader

    @staticmethod
    def _join_pages(
        raw_pages: List[tuple[int, str]],
    ) -> List[tuple[List[int], str]]:
        """
        Merge consecutive page texts, keeping a list of page numbers
        that each merged block spans.
        Returns list of ([page_nums], merged_text).
        """
        merged: List[tuple[List[int], str]] = []
        for page_num, text in raw_pages:
            # A sentence cut by the page break used to reach the chunker as
            # two fragments: the previous page ends mid-sentence and this one
            # opens mid-clause. Stitch the two pages when the boundary shows
            # that pattern; both page numbers are kept on the merged block.
            if merged:
                prev_pages, prev_text = merged[-1]
                tail = prev_text.rstrip()[-1:] if prev_text.rstrip() else ""
                head = text.lstrip()[:1]
                sentence_end = tail in ".!?\u3002\u300d\u300f\u201d)]"
                if tail and head and not sentence_end:
                    merged[-1] = (prev_pages + [page_num],
                                  prev_text.rstrip() + " " + text.lstrip())
                    continue
            merged.append(([page_num], text))
        return merged

    def _chunk_text(
        self,
        doc_id: str,
        pages: List[tuple[List[int], str]],
    ) -> Iterator[DocumentChunk]:
        """
        Split page texts into chunks of `chunk_min_size`–`chunk_max_size`
        characters, respecting paragraph boundaries where possible.
        Uses a sliding window with `chunk_overlap` overlap.
        """
        min_size = self.config.chunk_min_size
        max_size = self.config.chunk_max_size
        overlap = self.config.chunk_overlap

        # Concatenate all pages into one block, annotated with page numbers
        combined_parts: List[tuple[int, str]] = []
        for page_nums, text in pages:
            for line in text.splitlines(keepends=True):
                combined_parts.append((page_nums[0], line))

        # Build a flat text and a character→page mapping
        flat_text = ""
        char_page: List[int] = []
        for page_num, line in combined_parts:
            flat_text += line
            char_page.extend([page_num] * len(line))

        # Split on paragraph boundaries (double newline / blank line)
        paragraphs: List[tuple[str, int, int]] = []  # (text, start, end)
        for m in re.finditer(r"(?:^|\n)(.+?)(?=\n\n|\Z)", flat_text, re.DOTALL):
            para_text = m.group(0).strip()
            if para_text:
                paragraphs.append((para_text, m.start(), m.end()))

        if not paragraphs:
            # Fallback: treat entire text as one paragraph block
            paragraphs = [(flat_text, 0, len(flat_text))]

        chunk_index = 0
        buffer = ""
        buffer_pages: List[int] = []
        buffer_start = 0

        for para_text, p_start, p_end in paragraphs:
            # Determine which page this paragraph belongs to
            page_num = char_page[p_start] if p_start < len(char_page) else char_page[-1]

            # Paragraph itself exceeds max_size: flush buffer then split into windows
            if len(para_text) > max_size:
                if buffer:
                    yield self._make_chunk(doc_id, chunk_index, buffer, buffer_pages)
                    chunk_index += 1
                    buffer = ""
                    buffer_pages = []
                pos = 0
                bound = getattr(self.config, "chunk_boundary", "") or ""
                brx = re.compile(bound) if bound else None
                while pos < len(para_text):
                    end = min(pos + max_size, len(para_text))
                    if brx and end < len(para_text):
                        # Back off to the last boundary in the second half of
                        # the window, so a chunk starts where a sentence does.
                        window = para_text[pos:end]
                        hits = [m.end() for m in brx.finditer(window)
                                if m.end() > (max_size // 2)]
                        if hits:
                            end = pos + hits[-1]
                    yield self._make_chunk(doc_id, chunk_index, para_text[pos:end], [page_num])
                    chunk_index += 1
                    if end == len(para_text):
                        break
                    # Step back by the overlap, then forward to the next
                    # boundary: without this the next window opens inside the
                    # sentence the overlap cut through, which is what made 81%
                    # of chunks start mid-sentence even once the cut itself
                    # was boundary-aligned.
                    pos = max(0, end - overlap)
                    if brx and pos > 0:
                        nxt = brx.search(para_text, pos)
                        if nxt and nxt.end() < end:
                            pos = nxt.end()
                continue

            if len(buffer) + len(para_text) + 1 > max_size and buffer:
                # Emit the current buffer as a chunk
                yield self._make_chunk(doc_id, chunk_index, buffer, buffer_pages)
                chunk_index += 1
                # Carry-over overlap from the end of the current buffer. Cut
                # at a boundary when one is configured: slicing a fixed number
                # of characters starts the next chunk inside a sentence, and a
                # miner that reads the phrase before a figure then takes half
                # of one -- 81% of chunks from a federal rule began mid-sentence.
                overlap_text = buffer[-overlap:] if overlap < len(buffer) else buffer
                bound = getattr(self.config, "chunk_boundary", "") or ""
                if bound and overlap < len(buffer):
                    brx = re.compile(bound)
                    starts = [m.end() for m in brx.finditer(overlap_text)]
                    if starts:
                        overlap_text = overlap_text[starts[0]:]
                buffer = overlap_text + "\n" + para_text
                buffer_pages = list(
                    dict.fromkeys(
                        char_page[max(0, p_start - overlap): p_end]
                    )
                )
            else:
                buffer = (buffer + "\n" + para_text).strip()
                if page_num not in buffer_pages:
                    buffer_pages.append(page_num)

        # Emit the remaining buffer. A short tail is kept rather than dropped:
        # is_informative() downstream is the quality gate (>=40 chars, >=20
        # Hangul, >=50% alphanumeric), and it rejects the page furniture this
        # used to guard against. Requiring chunk_index > 0 silently discarded
        # every document whose whole body fits in one under-min_size buffer —
        # short notices, fee schedules, amendment rationales. On a 1,963-file
        # corpus that was 633 documents, 32% of it, producing no records at all.
        if buffer:
            if len(buffer) < min_size:
                logger.debug("Emitting short chunk (%d chars < min %d)",
                             len(buffer), min_size)
            yield self._make_chunk(doc_id, chunk_index, buffer, buffer_pages)

    @staticmethod
    def _make_chunk(
        doc_id: str, index: int, text: str, pages: List[int]
    ) -> DocumentChunk:
        return DocumentChunk(
            doc_id=doc_id,
            chunk_index=index,
            page_numbers=sorted(set(pages)) if pages else [0],
            text=text.strip(),
            char_count=len(text.strip()),
        )
