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
from dataclasses import dataclass
from typing import Dict, List, Tuple
from xml.etree import ElementTree as ET

logger = logging.getLogger("AEC_Pipeline.hwpx")

_SECTION_RE = re.compile(r"^Contents/section(\d+)\.xml$", re.IGNORECASE)

# A section of a few hundred pages is a few MB of XML. The caps stop an
# archive that declares small entries and inflates to gigabytes.
_MAX_SECTION_BYTES = 128 << 20
_MAX_TOTAL_BYTES = 512 << 20

@dataclass(frozen=True)
class XmlProfile:
    """Element names of one XML dialect (OWPML here, HWPML in hwp_extractor)."""
    p: str
    t: str
    tbl: str
    tr: str
    tc: str
    caption: str
    # Inline children of the text element that stand for a character.
    inline: Dict[str, str]
    # Subtrees that hold no body text: page furniture, layout caches, field
    # instructions, reviewer memos, shape alt text and equation script.
    skip: frozenset
    # Element carrying colAddr/rowAddr and colSpan/rowSpan; "" when the cell
    # element itself does.
    cell_addr: tuple = ()
    del_begin: str = ""
    del_end: str = ""


OWPML = XmlProfile(
    p="p", t="t", tbl="tbl", tr="tr", tc="tc", caption="caption",
    inline={"lineBreak": "\n", "tab": " ", "nbSpace": " ", "fwSpace": " ",
            "hyphen": "-"},
    skip=frozenset({"header", "footer", "linesegarray", "secPr", "parameters",
                    "hiddenComment", "shapeComment", "script", "pageNum",
                    "autoNum", "masterPage"}),
    cell_addr=("cellAddr", "cellSpan"),
    del_begin="deleteBegin", del_end="deleteEnd",
)

# A merged cell's text is repeated down the rows it spans only when it is a
# label. Repeating a paragraph-sized cell would multiply it in the corpus.
_FILL_MAX_CHARS = 40


class HwpxError(ValueError):
    """The file is not a readable HWP/HWPX document."""


def _local(tag) -> str:
    # Comments and processing instructions have a non-string tag.
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def table_lines(cells: List[dict]) -> str:
    """
    Lay table cells out as one line per row, cells joined by " | ".

    Each cell is {row, addr, rowspan, text} in document order: ``row`` counts
    the rows as stored and ``addr`` is the (row, column) the file states. When every cell states its grid address the address
    decides the layout, and a label merged over several rows is repeated in
    each of them: without that, the rows below it read as if the first column
    were missing.
    """
    addressed = all(c.get("addr") is not None for c in cells)
    grid: Dict[int, Dict[int, str]] = {}
    if addressed:
        for c in cells:
            row, col = c["addr"]
            grid.setdefault(row, {})[col] = c["text"]
        for c in cells:
            row, col = c["addr"]
            if c["text"] and len(c["text"]) <= _FILL_MAX_CHARS:
                for below in range(row + 1, row + max(1, c.get("rowspan") or 1)):
                    grid.setdefault(below, {}).setdefault(col, c["text"])
    else:
        for c in cells:
            row = grid.setdefault(c["row"], {})
            row[len(row)] = c["text"]
    lines = []
    for row in sorted(grid):
        texts = [grid[row][col] for col in sorted(grid[row])]
        if any(texts):
            lines.append(" | ".join(texts))
    return "\n".join(lines)


class XmlWalker:
    """Collects body text blocks from one section tree."""

    def __init__(self, profile: XmlProfile, root) -> None:
        self.x = profile
        self.deleting = False
        # Tracked deletions are dropped only when every begin mark has an
        # end mark; an unpaired mark would otherwise swallow the rest of the
        # section.
        self.track = False
        if profile.del_begin:
            names = [_local(e.tag) for e in root.iter()]
            begins = names.count(profile.del_begin)
            self.track = begins > 0 and begins == names.count(profile.del_end)

    def _mark(self, name: str) -> bool:
        if not self.track:
            return False
        if name == self.x.del_begin:
            self.deleting = True
        elif name == self.x.del_end:
            self.deleting = False
        else:
            return False
        return True

    def _text_of(self, t_elem) -> str:
        """Text of one text element, with inline control children resolved."""
        parts = [] if self.deleting else [t_elem.text or ""]
        for child in t_elem:
            name = _local(child.tag)
            if not self._mark(name) and not self.deleting:
                parts.append(self.x.inline.get(name, ""))
            if not self.deleting:
                parts.append(child.tail or "")
        return "".join(parts)

    def paragraph(self, p_elem) -> List[str]:
        """
        Blocks of one paragraph: its own text, then what is anchored in it.

        A table, text box or footnote sits inside a run of the paragraph that
        carries it. Its content follows the paragraph instead of being
        spliced into the middle of a sentence.
        """
        text: List[str] = []
        nested: List[str] = []

        def walk(elem) -> None:
            for child in elem:
                name = _local(child.tag)
                if not name or name in self.x.skip:
                    continue
                if name == self.x.t:
                    text.append(self._text_of(child))
                elif name == self.x.tbl:
                    nested.extend(self.table(child))
                elif name == self.x.p:
                    nested.extend(self.paragraph(child))
                elif not self._mark(name):
                    walk(child)

        walk(p_elem)
        own = "".join(text).strip()
        return ([own] if own else []) + nested

    def blocks(self, elem) -> List[str]:
        """Blocks of every paragraph and table below *elem*."""
        out: List[str] = []
        for child in elem:
            name = _local(child.tag)
            if not name or name in self.x.skip:
                continue
            if name == self.x.p:
                out.extend(self.paragraph(child))
            elif name == self.x.tbl:
                out.extend(self.table(child))
            else:
                out.extend(self.blocks(child))
        return out

    def _cell(self, tc_elem, row: int) -> dict:
        # A cell is one line; a table nested in it is flattened.
        text = " ".join(" ".join(b.split()) for b in self.blocks(tc_elem)
                        if b.strip())
        sources = [tc_elem] + [c for c in tc_elem
                               if _local(c.tag) in self.x.cell_addr]
        attrs: Dict[str, str] = {}
        for src in sources:
            for key, value in src.attrib.items():
                attrs.setdefault(_local(key).lower(), value)
        r, c = _int(attrs.get("rowaddr")), _int(attrs.get("coladdr"))
        return {"row": row, "text": text,
                "addr": (r, c) if r is not None and c is not None else None,
                "rowspan": _int(attrs.get("rowspan"), 1)}

    def table(self, tbl_elem) -> List[str]:
        """[caption..., table]; the table is one block so it chunks as a unit."""
        cells: List[dict] = []
        captions: List[str] = []
        row = 0
        for child in tbl_elem:
            name = _local(child.tag)
            if name == self.x.tr:
                cells.extend(self._cell(tc, row) for tc in child
                             if _local(tc.tag) == self.x.tc)
                row += 1
            elif name == self.x.caption:
                captions.extend(self.blocks(child))
        body = table_lines(cells)
        return captions + ([body] if body else [])


def parse_xml(data: bytes, what: str = "section XML"):
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise HwpxError(f"{what} is malformed: {exc}") from exc


def _section_text(data: bytes) -> str:
    # ElementTree never fetches external entities; a DTD is refused outright
    # because OWPML has none and internal entities are the expansion vector.
    head = data[:4096]
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        raise HwpxError("section XML declares a DTD")
    root = parse_xml(data)
    # A blank line between blocks is the paragraph boundary the chunker
    # splits on.
    return "\n\n".join(XmlWalker(OWPML, root).blocks(root))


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
