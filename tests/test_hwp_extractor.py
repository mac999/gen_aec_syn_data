"""HWP readers: HWPML and HWP 5.0, on files built in the test."""
import struct
import zlib

import pytest

from src.config import PipelineConfig
from src.hwp_extractor import hwp5_section_text, read_hwp
from src.hwpx_extractor import HwpxError, read_hwpx
from src.pdf_extractor import PDFExtractor
from src.webview import preview
from tests.test_hwpx_extractor import cell, para, section, write_hwpx

# ── HWPML ────────────────────────────────────────────────────────────────

def ml_p(text, extra=""):
    return f"<P><TEXT><CHAR>{text}</CHAR>{extra}</TEXT></P>"


def ml_cell(text, col, row, rowspan=1):
    return (f'<CELL ColAddr="{col}" RowAddr="{row}" ColSpan="1" '
            f'RowSpan="{rowspan}"><PARALIST>{ml_p(text)}</PARALIST></CELL>')


def hwpml(body, doctype='<!DOCTYPE HWPML [\n<!ENTITY nbsp "&#160;">\n]>'):
    return ('<?xml version="1.0" encoding="utf-8"?>' + doctype +
            '<HWPML Version="2.1"><HEAD><DOCSUMMARY><TITLE>머리 제목</TITLE>'
            '</DOCSUMMARY></HEAD><BODY>' + body + '</BODY>'
            '<TAIL><BINDATASTORAGE><BINDATA>aGVsbG8=</BINDATA></BINDATASTORAGE>'
            '</TAIL></HWPML>').encode("utf-8")


def test_hwpml_body_tables_and_furniture(tmp_path):
    table = ('<TABLE><ROW>' + ml_cell("부위", 0, 0) + ml_cell("피복두께", 1, 0)
             + '</ROW><ROW>' + ml_cell("기초", 0, 1, rowspan=2)
             + ml_cell("80 mm", 1, 1) + '</ROW><ROW>' + ml_cell("60 mm", 1, 2)
             + '</ROW></TABLE>')
    body = ('<SECTION Id="0">'
            + ml_p("제1조(목적)&nbsp;이 지침은<CHAR/>",
                   '<SECDEF><PAGEDEF/></SECDEF>'
                   '<HEADER><PARALIST>' + ml_p("머리말") + '</PARALIST></HEADER>'
                   '<FOOTER><PARALIST>' + ml_p("꼬리말") + '</PARALIST></FOOTER>')
            + "<P><TEXT><CHAR>줄<LINEBREAK/>바꿈<TAB/>끝</CHAR></TEXT></P>"
            + ml_p("다음 표에 따른다.", table)
            + '</SECTION><SECTION Id="1">' + ml_p("부칙") + '</SECTION>')
    f = tmp_path / "rule.hwp"
    f.write_bytes(hwpml(body))
    pages = read_hwp(f)
    assert [n for n, _ in pages] == [1, 2]
    assert pages[0][1] == ("제1조(목적) 이 지침은\n\n줄\n바꿈 끝\n\n다음 표에 따른다.\n\n"
                           "부위 | 피복두께\n기초 | 80 mm\n기초 | 60 mm")
    assert pages[1][1] == "부칙"


def test_hwpml_refuses_expanding_entities(tmp_path):
    f = tmp_path / "bomb.hwp"
    f.write_bytes(hwpml("<SECTION>" + ml_p("&b;") + "</SECTION>",
                        '<!DOCTYPE HWPML [<!ENTITY a "aaaa">'
                        '<!ENTITY b "&a;&a;&a;">]>'))
    with pytest.raises(HwpxError, match="DTD"):
        read_hwp(f)
    f.write_bytes(hwpml("<SECTION/>", '<!DOCTYPE HWPML SYSTEM "http://x/y.dtd">'))
    with pytest.raises(HwpxError, match="DTD"):
        read_hwp(f)


def test_unknown_container_is_refused(tmp_path):
    f = tmp_path / "x.hwp"
    f.write_bytes(b"plain text, not a document")
    with pytest.raises(HwpxError, match="not an HWP"):
        read_hwp(f)


# ── HWP 5.0 ──────────────────────────────────────────────────────────────

PARA, TEXT, CTRL, LIST, TABLE = 66, 67, 71, 72, 77


def rec(tag, level, data=b""):
    assert len(data) < 0xFFF
    return struct.pack("<I", tag | (level << 10) | (len(data) << 20)) + data


def wtext(*parts):
    """Paragraph text: str parts, or an int control code with its padding."""
    units = []
    for part in parts:
        if isinstance(part, int):
            units += [part] if part in (10, 13, 24, 30, 31) else [part] + [0] * 7
        else:
            raw = part.encode("utf-16-le")
            units += list(struct.unpack("<%dH" % (len(raw) // 2), raw))
    return struct.pack("<%dH" % len(units), *units)


def h5_para(level, *parts, ctrls=b""):
    return rec(PARA, level) + rec(TEXT, level + 1, wtext(*parts, 13)) + ctrls


def h5_cell(level, text, col, row, rowspan=1):
    head = struct.pack("<HHI4H", 1, 0, 0, col, row, 1, rowspan)
    return rec(LIST, level, head) + h5_para(level, text)


def h5_ctrl(level, name, body):
    return rec(CTRL, level, name[::-1]) + body


def sample_stream():
    table = h5_ctrl(1, b"tbl ", rec(TABLE, 2, b"\0" * 8)
                    + h5_cell(2, "구분", 0, 0, rowspan=2) + h5_cell(2, "기준", 1, 0)
                    + h5_cell(2, "40 mm", 1, 1))
    header = h5_ctrl(1, b"head", rec(LIST, 2, b"\0" * 8) + h5_para(2, "머리말"))
    note = h5_ctrl(1, b"fn  ", rec(LIST, 2, b"\0" * 8) + h5_para(2, "각주 내용"))
    return (h5_para(0, "제3조 본문", 9, "끝", 10, "둘째 줄")
            + h5_para(0, "표는 다음과 같다.", 11, ctrls=table + header + note)
            + h5_para(0, "😀 뒤 문단"))


def test_hwp5_records_to_text():
    assert hwp5_section_text(sample_stream()) == (
        "제3조 본문 끝\n둘째 줄\n\n표는 다음과 같다.\n\n"
        "구분 | 기준\n구분 | 40 mm\n\n각주 내용\n\n😀 뒤 문단")
    with pytest.raises(HwpxError, match="truncated"):
        hwp5_section_text(rec(TEXT, 0, b"ab")[:-1])


def cfb(streams):
    """A minimal OLE compound file: {'FileHeader': b, 'BodyText/Section0': b}.

    Streams are zero-padded to the 4096-byte mini-stream cutoff so that all
    of them sit in regular sectors, which keeps the writer to a FAT, a
    directory and the data. The reader ignores the padding: it follows the
    end of a deflate stream, and reads as empty records otherwise.
    """
    SECT, END, FREE, FATSECT = 512, 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFD
    sections = sorted(k for k in streams if k.startswith("BodyText/"))
    # sid: 0 root, 1 FileHeader, 2 BodyText, 3.. sections
    names = ["Root Entry", "FileHeader", "BodyText"] + [s.split("/")[1] for s in sections]
    datas = [b"", streams["FileHeader"].ljust(4096, b"\0"), b""] + [
        streams[s].ljust(4096, b"\0") for s in sections]
    n_dir = -(-len(names) // 4)
    fat = [FATSECT] + [i + 2 for i in range(n_dir - 1)] + [END]
    starts = []
    for data in datas:
        n = -(-len(data) // SECT)
        starts.append(len(fat) if n else END)
        fat += [len(fat) + i + 1 for i in range(n - 1)] + ([END] if n else [])
    assert len(fat) <= SECT // 4
    fat += [FREE] * (SECT // 4 - len(fat))

    def entry(i):
        name = names[i].encode("utf-16-le") + b"\0\0"
        kind = 5 if i == 0 else 1 if i == 2 else 2
        left = right = child = FREE
        if i == 0:
            child = 1
        elif i == 1:
            left = 2                                   # "BodyText" < "FileHeader"
        elif i == 2:
            child = 3
        elif i + 1 < len(names):
            right = i + 1
        return (name.ljust(64, b"\0") + struct.pack("<HBB3I", len(name), kind, 1,
                                                     left, right, child)
                + b"\0" * 36 + struct.pack("<IQ", starts[i], len(datas[i])))

    directory = b"".join(entry(i) for i in range(len(names)))
    directory = directory.ljust(n_dir * SECT, b"\0")
    header = (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 16
              + struct.pack("<HHHHH6xIIIIIIIII", 0x3E, 3, 0xFFFE, 9, 6,
                            0, 1, 1, 0, 4096, END, 0, END, 0)
              + struct.pack("<I", 0) + struct.pack("<I", FREE) * 108)
    body = b"".join(d.ljust(-(-len(d) // SECT) * SECT, b"\0") for d in datas)
    return header + struct.pack("<%dI" % (SECT // 4), *fat) + directory + body


def file_header(flags):
    return (b"HWP Document File".ljust(32, b"\0")
            + struct.pack("<II", 0x05000300, flags)).ljust(256, b"\0")


def deflate(data):
    z = zlib.compressobj(wbits=-15)
    return z.compress(data) + z.flush()


def test_hwp5_file(tmp_path):
    pytest.importorskip("olefile")
    f = tmp_path / "spec.hwp"
    f.write_bytes(cfb({
        "FileHeader": file_header(0x1),
        "BodyText/Section0": deflate(sample_stream()),
        "BodyText/Section1": deflate(h5_para(0, "부칙 문단")),
    }))
    pages = read_hwp(f)
    assert [n for n, _ in pages] == [1, 2]
    assert pages[0][1].startswith("제3조 본문 끝\n둘째 줄")
    assert pages[1][1] == "부칙 문단"

    f.write_bytes(cfb({"FileHeader": file_header(0x0),
                       "BodyText/Section0": h5_para(0, "비압축 문단")}))
    assert read_hwp(f) == [(1, "비압축 문단")]

    for flags, why in ((0x3, "password"), (0x5, "distribution")):
        f.write_bytes(cfb({"FileHeader": file_header(flags),
                           "BodyText/Section0": b""}))
        with pytest.raises(HwpxError, match=why):
            read_hwp(f)


# ── shared behaviour ─────────────────────────────────────────────────────

def test_hwpx_tracked_deletion_and_merged_cells(tmp_path):
    deleted = ('<hp:p><hp:run><hp:t>피복두께는 <hp:deleteBegin Id="1"/>30'
               '<hp:deleteEnd Id="1"/><hp:insertBegin Id="2"/>40'
               '<hp:insertEnd Id="2"/> mm 이상으로 한다.</hp:t></hp:run></hp:p>')
    across = ('<hp:p><hp:run><hp:t>유지<hp:deleteBegin Id="3"/>삭제 시작</hp:t>'
              '</hp:run></hp:p><hp:p><hp:run><hp:t>삭제 끝'
              '<hp:deleteEnd Id="3"/> 유지</hp:t></hp:run></hp:p>')

    def span_cell(text, col, row, rowspan):
        return cell(text, col, row).replace(
            "</hp:tc>", f'<hp:cellSpan colSpan="1" rowSpan="{rowspan}"/></hp:tc>')

    long_text = "이 셀은 여러 행에 걸쳐 병합된 긴 설명 문단이므로 행마다 반복하지 않는다."
    table = ('<hp:tbl><hp:tr>' + span_cell("기초", 0, 0, 2) + cell("80 mm", 1, 0)
             + span_cell(long_text, 2, 0, 2) + '</hp:tr><hp:tr>'
             + cell("60 mm", 1, 1) + '</hp:tr></hp:tbl>')
    f = write_hwpx(tmp_path / "d.hwpx", {
        "Contents/section0.xml": section(deleted + across + para("표", table)),
        # An unpaired mark must not swallow the rest of the section.
        "Contents/section1.xml": section(
            '<hp:p><hp:run><hp:t>앞<hp:deleteBegin Id="9"/>뒤</hp:t></hp:run></hp:p>'
            + para("다음 문단")),
    })
    first, second = (t for _, t in read_hwpx(f))
    assert first == ("피복두께는 40 mm 이상으로 한다.\n\n유지\n\n유지\n\n표\n\n"
                     f"기초 | 80 mm | {long_text}\n기초 | 60 mm")
    assert second == "앞뒤\n\n다음 문단"


def test_hwp_through_pipeline_entry_points(tmp_path):
    clause = ("콘크리트 타설 전에 거푸집과 동바리의 상태를 점검하고 이상이 있으면 "
              "즉시 보수하여야 한다. 피복두께는 40 mm 이상으로 한다.")
    f = tmp_path / "지침.hwp"
    f.write_bytes(hwpml("<SECTION>" + ml_p(clause) * 3 + "</SECTION>"))
    assert ".hwp" in PipelineConfig().input_extensions
    chunks = PDFExtractor(PipelineConfig()).extract_chunks(f)
    assert chunks and "피복두께는 40 mm 이상" in chunks[0].text
    assert preview.classify(f) == "text"
    assert clause in preview.text_content(f)["text"]
