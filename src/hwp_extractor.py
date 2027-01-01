"""
Reader for ``.hwp`` files.

The extension covers two unrelated containers, told apart by their first
bytes rather than by name:

* HWPML -- the document as one XML file (``<HWPML>``). The national law
  portal serves administrative rules this way under an ``.hwp`` name.
* HWP 5.0 -- an OLE compound file whose ``BodyText/Section<N>`` streams hold
  deflate-compressed binary records. Reading it needs ``olefile``.

Both yield the same ``[(section_number, text), ...]`` as the HWPX reader, and
tables are laid out by the same rule.
"""
from __future__ import annotations

import logging
import re
import struct
import zlib
from pathlib import Path
from typing import List, Optional, Tuple

from .hwpx_extractor import (HwpxError, XmlProfile, XmlWalker, _local,
                             parse_xml, table_lines)

logger = logging.getLogger("AEC_Pipeline.hwp")

_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_MAX_FILE_BYTES = 256 << 20
_MAX_SECTION_BYTES = 128 << 20

# ── HWPML ────────────────────────────────────────────────────────────────

HWPML = XmlProfile(
    p="P", t="CHAR", tbl="TABLE", tr="ROW", tc="CELL", caption="CAPTION",
    inline={"LINEBREAK": "\n", "TAB": " ", "NBSPACE": " ", "FWSPACE": " ",
            "HYPHEN": "-"},
    skip=frozenset({"HEADER", "FOOTER", "SECDEF", "COLDEF", "PARAMETERSET",
                    "HIDDENCOMMENT", "SHAPECOMMENT", "SCRIPT", "PAGENUM",
                    "AUTONUM", "MASTERPAGE"}),
)

# The only DTD content accepted: entities that stand for literal characters.
# HWPML files declare &nbsp; this way. An entity whose value refers to
# another entity is the expansion attack and is refused with everything else.
_DOCTYPE_RE = re.compile(rb"<!DOCTYPE\s+\w+\s*(?:\[(.*?)\])?\s*>", re.DOTALL)
_PLAIN_ENTITY_RE = re.compile(
    rb'<!ENTITY\s+\w+\s+"(?:[^"&%<]|&#x?[0-9A-Fa-f]{1,6};){0,16}"\s*>')


def _check_doctype(data: bytes) -> None:
    head = data[:8192]
    if b"<!DOCTYPE" not in head and b"<!ENTITY" not in head:
        return
    m = _DOCTYPE_RE.search(head)
    if not m or _PLAIN_ENTITY_RE.sub(b"", m.group(1) or b"").strip():
        raise HwpxError("HWPML declares a DTD that is not plain entities")
    if b"<!ENTITY" in data[m.end():m.end() + 8192]:
        raise HwpxError("HWPML declares entities outside its DTD")


def read_hwpml(data: bytes) -> List[Tuple[int, str]]:
    _check_doctype(data)
    root = parse_xml(data, "HWPML")
    if _local(root.tag) != "HWPML":
        raise HwpxError("not an HWPML document")
    pages: List[Tuple[int, str]] = []
    # Only BODY is walked: HEAD is style tables and TAIL is embedded images.
    sections = [s for body in root if _local(body.tag) == "BODY"
                for s in body if _local(s.tag) == "SECTION"]
    for number, section in enumerate(sections, start=1):
        text = "\n\n".join(XmlWalker(HWPML, section).blocks(section))
        if text.strip():
            pages.append((number, text))
    return pages


# ── HWP 5.0 ──────────────────────────────────────────────────────────────

_PARA_HEADER, _PARA_TEXT, _CTRL_HEADER, _LIST_HEADER, _TABLE = 66, 67, 71, 72, 77

# Control characters in paragraph text. A "char" control is one code unit;
# every other code below 32 is followed by 7 units of control data.
_CHAR_CONTROLS = {0, 10, 13, 24, 25, 26, 27, 28, 29, 30, 31}
_CONTROL_TEXT = {9: " ", 10: "\n", 24: "-", 30: " ", 31: " "}

# Controls whose paragraphs are not body text: header, footer, hidden comment.
_SKIP_CTRL = {b"head", b"foot", b"tcmt"}


class _Record:
    __slots__ = ("tag", "level", "data", "children")

    def __init__(self, tag: int, level: int, data: bytes) -> None:
        self.tag, self.level, self.data = tag, level, data
        self.children: List["_Record"] = []


def _records(stream: bytes) -> List[_Record]:
    """Parse a section stream into a tree following each record's level."""
    top: List[_Record] = []
    stack: List[_Record] = []
    pos, end = 0, len(stream)
    while pos + 4 <= end:
        (head,) = struct.unpack_from("<I", stream, pos)
        pos += 4
        size = head >> 20
        if size == 0xFFF:
            if pos + 4 > end:
                break
            (size,) = struct.unpack_from("<I", stream, pos)
            pos += 4
        if pos + size > end:
            raise HwpxError("section stream is truncated")
        rec = _Record(head & 0x3FF, (head >> 10) & 0x3FF, stream[pos:pos + size])
        pos += size
        while stack and stack[-1].level >= rec.level:
            stack.pop()
        (stack[-1].children if stack else top).append(rec)
        stack.append(rec)
    return top


def _para_text(data: bytes) -> str:
    units = struct.unpack_from("<%dH" % (len(data) // 2), data)
    out: List[int] = []
    i = 0
    while i < len(units):
        code = units[i]
        if code >= 32:
            out.append(code)
            i += 1
            continue
        out.extend(ord(ch) for ch in _CONTROL_TEXT.get(code, ""))
        i += 1 if code in _CHAR_CONTROLS else 8
    return struct.pack("<%dH" % len(out), *out).decode("utf-16-le", "replace")


def _ctrl_id(rec: _Record) -> bytes:
    # Stored as a little-endian UINT32 built from four characters.
    return rec.data[:4][::-1]


def _hwp5_paragraph(rec: _Record) -> List[str]:
    own = "".join(_para_text(c.data) for c in rec.children
                  if c.tag == _PARA_TEXT).strip()
    nested: List[str] = []
    for child in rec.children:
        if child.tag != _CTRL_HEADER or _ctrl_id(child) in _SKIP_CTRL:
            continue
        if _ctrl_id(child) == b"tbl ":
            nested.extend(_hwp5_table(child))
        else:
            nested.extend(_hwp5_blocks(child.children))
    return ([own] if own else []) + nested


def _hwp5_blocks(records: List[_Record]) -> List[str]:
    out: List[str] = []
    for rec in records:
        if rec.tag == _PARA_HEADER:
            out.extend(_hwp5_paragraph(rec))
        elif rec.tag == _CTRL_HEADER:
            if _ctrl_id(rec) not in _SKIP_CTRL:
                out.extend(_hwp5_blocks(rec.children))
        else:
            out.extend(_hwp5_blocks(rec.children))
    return out


def _hwp5_table(ctrl: _Record) -> List[str]:
    """
    A table control is a TABLE record followed by one LIST_HEADER per cell.
    The paragraphs of a cell follow its list header as siblings; a list that
    comes before the TABLE record is the caption.
    """
    cells: List[dict] = []
    captions: List[str] = []
    seen_table = False
    current: Optional[dict] = None
    parts: List[str] = []

    def close() -> None:
        nonlocal current, parts
        if current is not None:
            current["text"] = " ".join(" ".join(b.split()) for b in parts
                                       if b.strip())
            cells.append(current)
        elif parts:
            captions.extend(parts)
        current, parts = None, []

    for rec in ctrl.children:
        if rec.tag == _TABLE:
            close()
            seen_table = True
        elif rec.tag == _LIST_HEADER:
            close()
            parts = _hwp5_blocks(rec.children)
            if seen_table:
                addr, rowspan = None, 1
                if len(rec.data) >= 16:
                    # 8 bytes of list header, then col, row, colspan, rowspan.
                    col, row, _, rowspan = struct.unpack_from("<4H", rec.data, 8)
                    addr = (row, col)
                current = {"row": len(cells), "addr": addr, "rowspan": rowspan}
        elif rec.tag == _PARA_HEADER:
            parts.extend(_hwp5_paragraph(rec))
    close()
    body = table_lines(cells)
    return captions + ([body] if body else [])


def hwp5_section_text(stream: bytes) -> str:
    """Body text of one decompressed ``BodyText/Section<N>`` stream."""
    return "\n\n".join(_hwp5_blocks(_records(stream)))


def _inflate(data: bytes) -> bytes:
    inflater = zlib.decompressobj(-15)          # raw deflate, no zlib header
    try:
        out = inflater.decompress(data, _MAX_SECTION_BYTES + 1)
    except zlib.error as exc:
        raise HwpxError(f"section stream cannot be decompressed: {exc}") from exc
    if len(out) > _MAX_SECTION_BYTES:
        raise HwpxError("section stream exceeds the size limit")
    return out


def read_hwp5(path: Path) -> List[Tuple[int, str]]:
    try:
        import olefile  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "olefile is required for binary .hwp files: pip install olefile"
        ) from exc

    try:
        ole = olefile.OleFileIO(str(path))
    except OSError as exc:
        raise HwpxError(f"not a readable HWP 5.0 file: {exc}") from exc
    with ole:
        if not ole.exists("FileHeader"):
            raise HwpxError("no FileHeader stream; not an HWP 5.0 document")
        header = ole.openstream("FileHeader").read(256)
        if not header.startswith(b"HWP Document File") or len(header) < 40:
            raise HwpxError("FileHeader is not an HWP 5.0 signature")
        (flags,) = struct.unpack_from("<I", header, 36)
        if flags & 0x2:
            raise HwpxError("document is password-protected")
        if flags & 0x4:
            raise HwpxError("distribution documents are encrypted and "
                            "cannot be read")
        compressed = bool(flags & 0x1)

        numbered = sorted(
            (int(m.group(1)), "/".join(entry))
            for entry in ole.listdir(streams=True, storages=False)
            if len(entry) == 2 and entry[0] == "BodyText"
            and (m := re.fullmatch(r"Section(\d+)", entry[1]))
        )
        if not numbered:
            raise HwpxError("no BodyText/Section stream")
        pages: List[Tuple[int, str]] = []
        for number, (_, name) in enumerate(numbered, start=1):
            if ole.get_size(name) > _MAX_SECTION_BYTES:
                raise HwpxError("section stream exceeds the size limit")
            data = ole.openstream(name).read()
            text = hwp5_section_text(_inflate(data) if compressed else data)
            if text.strip():
                pages.append((number, text))
    return pages


def read_hwp(path: Path) -> List[Tuple[int, str]]:
    """
    Return ``[(section_number, text), ...]`` for an ``.hwp`` file of either
    kind. As with HWPX, the section number stands where a PDF has a page.

    Raises:
        HwpxError: unknown container, protected, malformed or oversized.
        ImportError: a binary file and ``olefile`` is not installed.
    """
    if path.stat().st_size > _MAX_FILE_BYTES:
        raise HwpxError("file exceeds the size limit")
    with open(path, "rb") as fh:
        magic = fh.read(8)
        if magic == _OLE_MAGIC:
            return read_hwp5(path)
        data = magic + fh.read()
    if b"<HWPML" in data[:8192]:
        return read_hwpml(data)
    if data[:17] == b"HWP Document File":
        raise HwpxError("HWP 3.0 files are not supported; save as HWPX")
    raise HwpxError("not an HWP 5.0 or HWPML document")
