"""
HWPX (KS X 6101, OWPML) text reader.

An .hwpx file is a ZIP archive whose body lives in ``Contents/section<N>.xml``.
Only the standard library is needed to read it: paragraphs are ``<hp:p>``,
text is ``<hp:t>`` inside ``<hp:run>``, and tables are ``<hp:tbl>`` /
``<hp:tr>`` / ``<hp:tc>`` holding further paragraphs.

Elements are matched on their local name. The namespace URI differs between
OWPML revisions and some writers bind another prefix, so a reader keyed on
``hp:`` or on one URI misses text in files that are otherwise valid.

The legacy binary ``.hwp`` format is a different container (OLE) and is not
read here; such a file has to be saved as HWPX first.
"""
from __future__ import annotations

import logging
import re
import zipfile
from pathlib import Path
from typing import List, Tuple
from xml.etree import ElementTree as ET

logger = logging.getLogger("AEC_Pipeline.hwpx")

_SECTION_RE = re.compile(r"^Contents/section(\d+)\.xml$", re.IGNORECASE)

# A section of a few hundred pages is a few MB of XML. The caps stop an
# archive that declares small entries and inflates to gigabytes.
_MAX_SECTION_BYTES = 128 << 20
_MAX_TOTAL_BYTES = 512 << 20

# Inline children of <hp:t> that stand for a character.
_INLINE_TEXT = {"lineBreak": "\n", "tab": " ", "nbSpace": " ", "fwSpace": " ",
                "hyphen": "-"}

# Subtrees that hold no body text: page furniture, layout caches, field
# instructions, reviewer memos, shape alt text and equation script.
_SKIP = {"header", "footer", "linesegarray", "secPr", "parameters",
         "hiddenComment", "shapeComment", "script", "pageNum", "autoNum",
         "masterPage"}


class HwpxError(ValueError):
    """The file is not a readable HWPX document."""


def _local(tag) -> str:
    # Comments and processing instructions have a non-string tag.
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _text_of(t_elem) -> str:
    """Text of one <hp:t>, with inline control children resolved."""
    parts = [t_elem.text or ""]
    for child in t_elem:
        parts.append(_INLINE_TEXT.get(_local(child.tag), ""))
        parts.append(child.tail or "")
    return "".join(parts)


def _paragraph(p_elem) -> Tuple[str, List[str]]:
    """
    Return (paragraph text, blocks nested in it).

    A table, text box or footnote is anchored inside a run of the paragraph
    that carries it. Its content is returned separately so it follows the
    paragraph instead of being spliced into the middle of a sentence.
    """
    text: List[str] = []
    nested: List[str] = []

    def walk(elem) -> None:
        for child in elem:
            name = _local(child.tag)
            if not name or name in _SKIP:
                continue
            if name == "t":
                text.append(_text_of(child))
            elif name == "tbl":
                nested.extend(_table(child))
            elif name == "p":
                nested.extend(_blocks_of_paragraph(child))
            else:
                walk(child)

    walk(p_elem)
    return "".join(text).strip(), nested


def _blocks_of_paragraph(p_elem) -> List[str]:
    text, nested = _paragraph(p_elem)
    return ([text] if text else []) + nested


def _cell_text(tc_elem) -> str:
    """All text of a table cell on one line; a nested table is flattened."""
    blocks: List[str] = []

    def walk(elem) -> None:
        for child in elem:
            name = _local(child.tag)
            if not name or name in _SKIP:
                continue
            if name == "p":
                blocks.extend(_blocks_of_paragraph(child))
            else:
                walk(child)

    walk(tc_elem)
    return " ".join(" ".join(b.split()) for b in blocks if b.strip())


def _table(tbl_elem) -> List[str]:
    """
    Return [caption..., table], the table as one block with a line per row.

    Rows stay in one block so the chunker treats the table as a unit. A
    merged cell appears once, in the row where it starts, which is how the
    file stores it.
    """
    rows: List[str] = []
    captions: List[str] = []
    for child in tbl_elem:
        name = _local(child.tag)
        if name == "tr":
            cells = [_cell_text(tc) for tc in child if _local(tc.tag) == "tc"]
            if any(cells):
                rows.append(" | ".join(cells))
        elif name == "caption":
            for p in child.iter():
                if _local(p.tag) == "p":
                    captions.extend(_blocks_of_paragraph(p))
    return captions + (["\n".join(rows)] if rows else [])


def _section_text(data: bytes) -> str:
    # ElementTree never fetches external entities; a DTD is refused outright
    # because OWPML has none and internal entities are the expansion vector.
    head = data[:4096]
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        raise HwpxError("section XML declares a DTD")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise HwpxError(f"section XML is malformed: {exc}") from exc

    blocks: List[str] = []

    def walk(elem) -> None:
        for child in elem:
            name = _local(child.tag)
            if not name or name in _SKIP:
                continue
            if name == "p":
                blocks.extend(_blocks_of_paragraph(child))
            elif name == "tbl":
                blocks.extend(_table(child))
            else:
                walk(child)

    walk(root)
    # A blank line between blocks is the paragraph boundary the chunker
    # splits on.
    return "\n\n".join(blocks)


def _is_encrypted(archive: zipfile.ZipFile) -> bool:
    try:
        manifest = archive.read("META-INF/manifest.xml")
    except KeyError:
        return False
    return b"encryption-data" in manifest


def read_hwpx(path: Path) -> List[Tuple[int, str]]:
    """
    Return ``[(section_number, text), ...]`` for the sections of *path*.

    HWPX stores no page boundaries -- pagination is decided when the document
    is laid out -- so the 1-based section number stands where a PDF has a page
    number.

    Raises:
        HwpxError: not a ZIP, no section, password-protected, or oversized.
    """
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise HwpxError(
            "not an HWPX archive (a binary .hwp must be saved as .hwpx first)"
        ) from exc

    with archive:
        if _is_encrypted(archive):
            raise HwpxError("document is password-protected")

        sections = sorted(
            (int(m.group(1)), info)
            for info in archive.infolist()
            if (m := _SECTION_RE.match(info.filename))
        )
        if not sections:
            raise HwpxError("no Contents/section*.xml in archive")

        total = 0
        pages: List[Tuple[int, str]] = []
        for number, (_, info) in enumerate(sections, start=1):
            total += info.file_size
            if info.file_size > _MAX_SECTION_BYTES or total > _MAX_TOTAL_BYTES:
                raise HwpxError("section XML exceeds the size limit")
            with archive.open(info) as fh:
                # The declared size is not trusted: read one byte past the cap.
                data = fh.read(_MAX_SECTION_BYTES + 1)
            if len(data) > _MAX_SECTION_BYTES:
                raise HwpxError("section XML exceeds the size limit")
            text = _section_text(data)
            if text.strip():
                pages.append((number, text))
    return pages
