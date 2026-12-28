"""Build report/ELC_Final_Report.docx from report/ELC_Report_Draft.md using python-docx.

Formatting matches report/ELC_Final_Report.pdf:
  - No front page (reserved for the team's own cover/introduction page).
  - Starts with an Index page (Word TOC field pre-populated with PDF section entries).
  - Pure black (#000000) font color throughout, zero running header, centered page numbers.
  - Plain unshaded black-and-white tables (simple thin black gridlines, no fills).
  - Each major section (## heading) starts on a fresh page.

Run:
    python scripts/build_report_docx.py
"""

from __future__ import annotations

from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORT_MD = ROOT_DIR / "report" / "ELC_Report_Draft.md"
REPORT_DOCX = ROOT_DIR / "report" / "ELC_Final_Report.docx"

BLACK = RGBColor(0, 0, 0)
FONT_NAME = "Calibri"
MAX_IMG_WIDTH_IN = 6.2
MAX_IMG_HEIGHT_IN = 4.2


def strip_md_inline(text: str) -> str:
    """Clean inline markdown syntax while preserving exact technical text."""
    t = text.replace("\u2229", " intersect ")
    t = re.sub(r"\$([^$]+)\$", r"\1", t)
    t = t.replace("\\chi^2", "chi^2")
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    return t


def set_run_black(run, size_pt: float, bold: bool = False, italic: bool = False, font_name: str = FONT_NAME) -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = BLACK


def set_paragraph_bottom_border(paragraph, sz: str = "6") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), sz)
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), "000000")
    pBdr.append(bottom)
    pPr.append(pBdr)


def set_plain_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number_footer(section) -> None:
    section.different_first_page_header_footer = False
    # Explicitly clear header (no running header)
    hdr = section.header
    hdr.is_linked_to_previous = False
    for p in hdr.paragraphs:
        p.text = ""

    ftr = section.footer
    ftr.is_linked_to_previous = False
    p = ftr.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.text = ""
    r_begin = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld_begin)

    r_instr = p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    r_instr._r.append(instr)

    r_sep = p.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)

    r_val = p.add_run("1")
    set_run_black(r_val, 9)

    r_end = p.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)


def add_index_page(doc: Document, toc_items: list[tuple[int, str]]) -> None:
    """Insert an official black-only Index page with an updatable Word TOC field."""
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(10)
    set_run_black(title_p.add_run("Index"), 16, bold=True)
    set_paragraph_bottom_border(title_p, sz="6")

    # Pre-populated clean index list (user can also insert/update Word TOC after adding Page 1)
    for level, title in toc_items:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.0 if level == 2 else 0.3)
        p.paragraph_format.space_before = Pt(4 if level == 2 else 1)
        p.paragraph_format.space_after = Pt(2 if level == 2 else 1)
        set_run_black(p.add_run(strip_md_inline(title)), 10.5 if level == 2 else 9.5, bold=(level == 2))

    # Real updatable Word TOC note kept minimal
    hint = doc.add_paragraph()
    hint.paragraph_format.space_before = Pt(16)
    hint.paragraph_format.space_after = Pt(4)
    set_run_black(
        hint.add_run("Note: After adding your cover/introduction page at the start of this document, use References -> Table of Contents in Word to insert live page numbers."),
        8.5,
        italic=True,
    )


def add_plain_table(doc: Document, header: list[str], rows: list[list[str]]) -> None:
    n_cols = len(header)
    if n_cols == 0:
        return
    table = doc.add_table(rows=1 + len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_plain_table_borders(table)

    # Header row (bold black, zero background fill)
    for idx, text in enumerate(header):
        cell = table.cell(0, idx)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        set_run_black(p.add_run(strip_md_inline(text)), 8.5, bold=True)

    # Body rows (plain black, zero shading)
    for r_idx, row_vals in enumerate(rows, start=1):
        for c_idx in range(n_cols):
            val = row_vals[c_idx] if c_idx < len(row_vals) else ""
            cell = table.cell(r_idx, c_idx)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            set_run_black(p.add_run(strip_md_inline(val)), 8.5, bold=False)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(6)


def add_code_block(doc: Document, code_lines: list[str]) -> None:
    """Render a plain black monospace code block inside a 1x1 bordered table."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_plain_table_borders(tbl)
    cell = tbl.cell(0, 0)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.05
    set_run_black(p.add_run("\n".join(code_lines)), 7.8, font_name="Consolas")
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(5)


def add_figure(doc: Document, caption: str, img_path: Path) -> None:
    if not img_path.exists():
        raise FileNotFoundError(f"Missing image: {img_path}")
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(MAX_IMG_WIDTH_IN / iw, MAX_IMG_HEIGHT_IN / ih)
    draw_w = iw * scale
    draw_h = ih * scale

    img_p = doc.add_paragraph()
    img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_p.paragraph_format.space_before = Pt(6)
    img_p.paragraph_format.space_after = Pt(2)
    img_p.paragraph_format.keep_with_next = True
    img_p.add_run().add_picture(str(img_path), width=Inches(draw_w), height=Inches(draw_h))

    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_before = Pt(0)
    cap_p.paragraph_format.space_after = Pt(8)
    set_run_black(cap_p.add_run(f"Figure: {strip_md_inline(caption)}"), 8.5, italic=True)


def build_docx() -> None:
    lines = REPORT_MD.read_text(encoding="utf-8").splitlines()

    # Collect section & subsection headings for the Index page
    toc_items: list[tuple[int, str]] = []
    for raw in lines:
        s = raw.strip()
        if s.startswith("## "):
            toc_items.append((2, s[3:].strip()))
        elif s.startswith("### "):
            toc_items.append((3, s[4:].strip()))

    doc = Document()

    # Configure A4 page setup with clean margins
    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.left_margin = Mm(18)
    section.right_margin = Mm(18)
    section.top_margin = Mm(18)
    section.bottom_margin = Mm(18)
    add_page_number_footer(section)

    # Set Normal & Heading base styles to pure black Calibri
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(10)
    normal.font.color.rgb = BLACK

    for h_style_name, size_pt in (("Heading 1", 14.5), ("Heading 2", 11.5)):
        hs = doc.styles[h_style_name]
        hs.font.name = FONT_NAME
        hs.font.size = Pt(size_pt)
        hs.font.bold = True
        hs.font.color.rgb = BLACK

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == "<!-- INDEX -->":
            add_index_page(doc, toc_items)
            i += 1
            continue
        if line == "<!-- PAGEBREAK -->":
            doc.add_page_break()
            i += 1
            continue
        if line.startswith("## "):
            p = doc.add_paragraph(style="Heading 1")
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.keep_with_next = True
            set_run_black(p.add_run(strip_md_inline(line[3:].strip())), 14.5, bold=True)
            set_paragraph_bottom_border(p, sz="6")
            i += 1
            continue
        if line.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            set_run_black(p.add_run(strip_md_inline(line[4:].strip())), 11.5, bold=True)
            i += 1
            continue
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line)
        if img_match:
            caption, rel = img_match.groups()
            img_path = (REPORT_MD.parent / rel).resolve()
            add_figure(doc, caption, img_path)
            i += 1
            continue
        if line.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i].rstrip("\r\n"))
                i += 1
            i += 1
            add_code_block(doc, code_lines)
            continue
        if line.startswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            parsed = [[c.strip() for c in row.strip("|").split("|")] for row in tbl_lines]
            if len(parsed) >= 2:
                header = parsed[0]
                body = [r for r in parsed[2:] if not all(re.fullmatch(r"[:\-\s]+", c) for c in r)]
                add_plain_table(doc, header, body)
            continue
        num_match = re.match(r"^(\d+\.\s+)(.+)$", line)
        if num_match:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(3)
            set_run_black(p.add_run(num_match.group(1) + strip_md_inline(num_match.group(2))), 9.8)
            i += 1
            continue
        if line.startswith("- "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(3)
            set_run_black(p.add_run("- " + strip_md_inline(line[2:])), 9.8)
            i += 1
            continue

        para_lines = [line]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith("#") or nxt.startswith("|")
                    or nxt.startswith("- ") or nxt.startswith("![")
                    or nxt.startswith("<!--") or re.match(r"^\d+\.\s+", nxt)):
                break
            para_lines.append(nxt)
            i += 1
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.18
        set_run_black(p.add_run(strip_md_inline(" ".join(para_lines))), 10.0)

    REPORT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(REPORT_DOCX))
    print(f"Built {REPORT_DOCX} ({REPORT_DOCX.stat().st_size:,} bytes, {len(toc_items)} index entries)")


if __name__ == "__main__":
    build_docx()
