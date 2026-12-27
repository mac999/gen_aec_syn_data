"""HWPX reader against archives built in the test (no Hancom-made fixture)."""
import zipfile
from pathlib import Path

import pytest

from src.config import PipelineConfig
from src.hwpx_extractor import HwpxError, read_hwpx
from src.pdf_extractor import PDFExtractor
from src.webview import preview, scanner

HP = "http://www.hancom.co.kr/hwpml/2011/paragraph"
HS = "http://www.hancom.co.kr/hwpml/2011/section"


def para(text, extra=""):
    return (f'<hp:p><hp:run><hp:t>{text}</hp:t>{extra}</hp:run>'
            f'<hp:linesegarray><hp:lineseg textpos="0"/></hp:linesegarray></hp:p>')


def cell(text, col, row, inner=""):
    return (f'<hp:tc><hp:subList>{para(text)}{inner}</hp:subList>'
            f'<hp:cellAddr colAddr="{col}" rowAddr="{row}"/></hp:tc>')


def section(body, hp=HP, hs=HS):
    return (f'<?xml version="1.0" encoding="UTF-8"?>'
            f'<hs:sec xmlns:hs="{hs}" xmlns:hp="{hp}">{body}</hs:sec>').encode("utf-8")


def write_hwpx(path: Path, sections, manifest=b"<manifest/>"):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/hwp+zip")
        z.writestr("META-INF/manifest.xml", manifest)
        z.writestr("Contents/header.xml", "<head/>")
        for name, data in sections.items():
            z.writestr(name, data)
    return path


def test_paragraphs_inline_controls_and_section_order(tmp_path):
    f = write_hwpx(tmp_path / "a.hwpx", {
        # Written out of order, and 10 must sort after 2.
        "Contents/section10.xml": section(para("셋째 구역")),
        "Contents/section0.xml": section(
            para("제1조(목적) 이 기준은<hp:lineBreak/>안전을<hp:tab/>정한다.")
            + para("") + para("둘째 문단")),
        "Contents/section2.xml": section(para("둘째 구역")),
    })
    pages = read_hwpx(f)
    assert [n for n, _ in pages] == [1, 2, 3]
    assert pages[0][1] == "제1조(목적) 이 기준은\n안전을 정한다.\n\n둘째 문단"
    assert pages[1][1] == "둘째 구역" and pages[2][1] == "셋째 구역"


def test_table_rows_nested_table_and_caption(tmp_path):
    inner = ('<hp:p><hp:run><hp:tbl><hp:tr>' + cell("안쪽", 0, 0)
             + '</hp:tr></hp:tbl></hp:run></hp:p>')
    table = ('<hp:tbl><hp:caption><hp:subList>' + para("표 1. 허용오차")
             + '</hp:subList></hp:caption>'
             '<hp:tr>' + cell("구분", 0, 0) + cell("기준", 1, 0) + '</hp:tr>'
             '<hp:tr>' + cell("피복두께", 0, 1) + cell("40 mm", 1, 1, inner)
             + '</hp:tr></hp:tbl>')
    f = write_hwpx(tmp_path / "t.hwpx", {
        "Contents/section0.xml": section(para("앞 문단", table) + para("뒷 문단"))})
    text = read_hwpx(f)[0][1]
    assert text == ("앞 문단\n\n표 1. 허용오차\n\n"
                    "구분 | 기준\n피복두께 | 40 mm 안쪽\n\n뒷 문단")


def test_furniture_skipped_footnote_and_textbox_kept(tmp_path):
    body = para("본문", (
        '<hp:ctrl><hp:header><hp:subList>' + para("머리말") + '</hp:subList></hp:header>'
        '<hp:footer><hp:subList>' + para("꼬리말") + '</hp:subList></hp:footer>'
        '<hp:footNote><hp:subList>' + para("각주 내용") + '</hp:subList></hp:footNote>'
        '<hp:fieldBegin type="HYPERLINK"><hp:parameters>'
        '<hp:stringParam>http://x</hp:stringParam></hp:parameters></hp:fieldBegin>'
        '</hp:ctrl>'
        '<hp:rect><hp:shapeComment>사각형입니다.</hp:shapeComment>'
        '<hp:drawText><hp:subList>' + para("글상자") + '</hp:subList></hp:drawText></hp:rect>'
        '<hp:equation><hp:script>x over y</hp:script></hp:equation>'))
    f = write_hwpx(tmp_path / "c.hwpx", {"Contents/section0.xml": section(body)})
    assert read_hwpx(f)[0][1] == "본문\n\n각주 내용\n\n글상자"


def test_other_namespace_uri_and_no_prefix(tmp_path):
    bare = ('<sec><p><run><t>접두사 없는 문서</t></run></p></sec>').encode("utf-8")
    f = write_hwpx(tmp_path / "n.hwpx", {
        "Contents/section0.xml": section(
            para("2016 이름공간"),
            hp="http://www.hancom.co.kr/hwpml/2016/paragraph",
            hs="http://www.hancom.co.kr/hwpml/2016/section"),
        "Contents/section1.xml": bare,
    })
    assert [t for _, t in read_hwpx(f)] == ["2016 이름공간", "접두사 없는 문서"]


def test_rejects_unreadable_files(tmp_path):
    binary = tmp_path / "old.hwpx"
    binary.write_bytes(b"\xd0\xcf\x11\xe0 not a zip")
    with pytest.raises(HwpxError, match="not an HWPX archive"):
        read_hwpx(binary)

    with zipfile.ZipFile(tmp_path / "empty.hwpx", "w") as z:
        z.writestr("mimetype", "application/hwp+zip")
    with pytest.raises(HwpxError, match="no Contents/section"):
        read_hwpx(tmp_path / "empty.hwpx")

    locked = write_hwpx(
        tmp_path / "locked.hwpx", {"Contents/section0.xml": b"\x00\x01"},
        manifest=b'<odf:manifest><odf:file-entry><odf:encryption-data/>'
                 b'</odf:file-entry></odf:manifest>')
    with pytest.raises(HwpxError, match="password"):
        read_hwpx(locked)

    bomb = (b'<?xml version="1.0"?><!DOCTYPE s [<!ENTITY a "aaaa">]>'
            b'<sec><p><run><t>&a;</t></run></p></sec>')
    with pytest.raises(HwpxError, match="DTD"):
        read_hwpx(write_hwpx(tmp_path / "dtd.hwpx", {"Contents/section0.xml": bomb}))

    with pytest.raises(HwpxError, match="malformed"):
        read_hwpx(write_hwpx(tmp_path / "bad.hwpx",
                             {"Contents/section0.xml": b"<sec><p></sec>"}))


def test_extract_chunks_from_hwpx(tmp_path):
    clause = ("콘크리트 타설 전에 거푸집과 동바리의 상태를 점검하고 이상이 있으면 "
              "즉시 보수하여야 한다. 피복두께는 40 mm 이상으로 한다.")
    f = write_hwpx(tmp_path / "기준.hwpx", {
        "Contents/section0.xml": section(para(clause) + para(clause)),
        "Contents/section1.xml": section(para("부칙 " + clause)),
    })
    chunks = PDFExtractor(PipelineConfig()).extract_chunks(f)
    assert chunks and chunks[0].doc_id == "기준"
    assert "피복두께는 40 mm 이상" in chunks[0].text
    assert {n for c in chunks for n in c.page_numbers} <= {1, 2}


def test_binary_hwp_is_refused(tmp_path):
    f = tmp_path / "old.hwp"
    f.write_bytes(b"\xd0\xcf\x11\xe0")
    with pytest.raises(ValueError, match="save it as .hwpx"):
        PDFExtractor(PipelineConfig()).extract_chunks(f)


def test_discovery_cli_and_webview(tmp_path, monkeypatch):
    assert ".hwpx" in PipelineConfig().input_extensions
    assert ".hwpx" in scanner.INPUT_EXTS

    from src.cli import _parse_args
    monkeypatch.setattr("sys.argv", ["main.py", "--pdf", "a.pdf", "--hwpx", "b.hwpx"])
    args = _parse_args(PipelineConfig())
    assert [p.name for p in args.pdfs] == ["a.pdf", "b.hwpx"]

    f = write_hwpx(tmp_path / "v.hwpx", {"Contents/section0.xml": section(para("미리보기"))})
    assert preview.classify(f) == "text"
    assert preview.text_content(f)["text"] == "미리보기"
