"""Build report/ELC_Final_Report.pdf from report/ELC_Report_Draft.md using fpdf2.

Formatting rules:
  - No front page (reserved for the team's own cover/introduction page).
  - Starts with a 2-pass Index (Table of Contents) with exact computed page numbers.
  - Pure black (#000000) typography throughout, zero running header, plain unshaded tables.
  - Each major section (## heading) starts on a fresh page.

Run:
    python scripts/build_report_pdf.py
"""

from __future__ import annotations

from pathlib import Path
import re

from fpdf import FPDF
from fpdf.fonts import FontFace
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORT_MD = ROOT_DIR / "report" / "ELC_Report_Draft.md"
REPORT_PDF = ROOT_DIR / "report" / "ELC_Final_Report.pdf"

CHAR_MAP = {
    "\u2014": "-",
    "\u2013": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2026": "...",
    "\u2229": " intersect ",
    "\u2248": "~=",
    "\u00d7": "x",
    "\u00b0": " deg",
    "\u03c3": "sigma",
    "\u03c7": "chi",
    "\u00b2": "^2",
    "\u2192": "->",
    "\u00b7": "|",
    "\u2022": "-",
}


def sanitize(text: str) -> str:
    """Strip inline markdown syntax and map non-latin-1 glyphs cleanly."""
    t = text
    for k, v in CHAR_MAP.items():
        t = t.replace(k, v)
    t = re.sub(r"\$([^$]+)\$", r"\1", t)
    t = t.replace("\\chi^2", "chi^2")
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    return t.encode("latin-1", "replace").decode("latin-1")


class OfficialReportPDF(FPDF):
    def header(self) -> None:
        # Intentionally empty: no running header per formatting specification
        return

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(0, 0, 0)
        offset = 1 if (ROOT_DIR / "report" / "ELC_Front.pdf").exists() else 0
        self.cell(0, 8, f"{self.page_no() + offset}", align="C")

    def add_index_page(self, toc_entries: list[tuple[int, str, int]]) -> None:
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(0, 0, 0)
        self.multi_cell(0, 9, "Index", align="L")
        self.set_draw_color(0, 0, 0)
        self.set_line_width(0.35)
        self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
        self.ln(6)

        for level, title, page_num in toc_entries:
            clean_title = sanitize(title)
            indent = 0 if level == 2 else 7
            self.set_font("Helvetica", "B" if level == 2 else "", 10.0 if level == 2 else 9.2)
            self.set_text_color(0, 0, 0)
            self.set_x(self.l_margin + indent)
            title_w = self.epw - indent - 18
            y_start = self.get_y()
            self.multi_cell(title_w, 6.0 if level == 2 else 5.2, clean_title, align="L")
            y_end = self.get_y()
            self.set_xy(self.w - self.r_margin - 16, y_start)
            self.cell(16, 6.0 if level == 2 else 5.2, str(page_num), align="R")
            self.set_y(y_end + (1.2 if level == 2 else 0.4))

    def add_heading(self, level: int, text: str) -> None:
        clean = sanitize(text)
        self.set_text_color(0, 0, 0)
        if level == 2:
            self.set_font("Helvetica", "B", 14.5)
            self.multi_cell(0, 8, clean, align="L")
            self.set_draw_color(0, 0, 0)
            self.set_line_width(0.3)
            self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
            self.ln(5)
        else:
            if self.get_y() > 252:
                self.add_page()
            self.ln(2.5)
            self.set_font("Helvetica", "B", 11)
            self.multi_cell(0, 6.5, clean, align="L")
            self.ln(1.2)

    def add_paragraph(self, text: str) -> None:
        self.set_font("Helvetica", "", 9.8)
        self.set_text_color(0, 0, 0)
        self.multi_cell(0, 5.4, sanitize(text), align="L")
        self.ln(2.2)

    def add_bullet(self, text: str, prefix: str = "- ") -> None:
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(0, 0, 0)
        self.set_x(self.l_margin + 4)
        self.multi_cell(self.epw - 4, 5.2, prefix + sanitize(text), align="L")
        self.ln(1.0)

    def add_plain_table(self, header: list[str], rows: list[list[str]]) -> None:
        """Render a plain, unshaded official black-and-white table."""
        n_cols = len(header)
        if n_cols == 0:
            return
        col_weights = []
        for i, h in enumerate(header):
            h_clean = sanitize(h)
            longest_hdr_word = max((len(w) for w in h_clean.split()), default=4)
            max_body = max((len(sanitize(r[i])) for r in rows if i < len(r)), default=4)
            col_weights.append(max(8, longest_hdr_word + 3, min(40, max(len(h_clean), max_body))))
        total_w = sum(col_weights)
        col_widths = [self.epw * (w / total_w) for w in col_weights]

        if self.get_y() > 235:
            self.add_page()

        self.set_text_color(0, 0, 0)
        self.set_draw_color(0, 0, 0)
        self.set_line_width(0.2)
        self.set_font("Helvetica", "", 8.2)
        plain_hdr = FontFace(emphasis="BOLD", color=(0, 0, 0), fill_color=None)
        with self.table(
            col_widths=col_widths,
            text_align="LEFT",
            line_height=5.0,
            padding=1.8,
            borders_layout="ALL",
            first_row_as_headings=True,
            headings_style=plain_hdr,
            cell_fill_mode="NONE",
        ) as table:
            hdr_row = table.row()
            for cell_txt in header:
                hdr_row.cell(sanitize(cell_txt))
            for row_vals in rows:
                t_row = table.row()
                for idx in range(n_cols):
                    val = row_vals[idx] if idx < len(row_vals) else ""
                    t_row.cell(sanitize(val))
        self.ln(3.5)

    def add_code_block(self, code_lines: list[str]) -> None:
        """Render a plain black monospace code block with a thin black outline."""
        line_h = 3.9
        pad = 2.5
        block_h = len(code_lines) * line_h + 2 * pad
        if self.get_y() + block_h > self.h - self.b_margin and block_h < 180:
            self.add_page()
        self.set_font("Courier", "", 7.2)
        self.set_text_color(0, 0, 0)
        self.set_draw_color(0, 0, 0)
        self.set_line_width(0.2)
        y_top = self.get_y()
        self.ln(pad)
        for cl in code_lines:
            safe = cl.encode("latin-1", "replace").decode("latin-1")
            if len(safe) > 102:
                safe = safe[:99] + "..."
            self.set_x(self.l_margin + pad)
            self.cell(self.epw - 2 * pad, line_h, safe, ln=1)
        y_bot = self.get_y() + pad
        if y_bot > y_top:
            self.rect(self.l_margin, y_top, self.epw, y_bot - y_top)
        self.set_y(y_bot + 3.0)

    def add_figure(self, caption: str, img_path: Path) -> None:
        if not img_path.exists():
            raise FileNotFoundError(f"Missing report image: {img_path}")
        with Image.open(img_path) as im:
            iw, ih = im.size
        max_w = self.epw
        max_h = 104.0
        scale = min(max_w / iw, max_h / ih)
        draw_w = iw * scale
        draw_h = ih * scale

        if self.get_y() + draw_h + 13 > self.h - self.b_margin:
            self.add_page()

        x_pos = self.l_margin + (self.epw - draw_w) / 2.0
        self.image(str(img_path), x=x_pos, y=self.get_y(), w=draw_w, h=draw_h)
        self.ln(draw_h + 1.5)
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(0, 0, 0)
        self.multi_cell(0, 4.6, f"Figure: {sanitize(caption)}", align="C")
        self.ln(3.5)


def render_document(lines: list[str], toc_entries: list[tuple[int, str, int]] | None) -> tuple[OfficialReportPDF, list[tuple[int, str, int]]]:
    """Single rendering pass; returns the PDF object and recorded (level, title, page_no) TOC."""
    pdf = OfficialReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(16, 16, 16)
    pdf.add_page()

    recorded_toc: list[tuple[int, str, int]] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == "<!-- INDEX -->":
            if toc_entries is not None:
                pdf.add_index_page(toc_entries)
            else:
                # Reserve equivalent single-page space during pass 1
                pdf.add_index_page([(2, "Placeholder", 2)])
            i += 1
            continue
        if line == "<!-- PAGEBREAK -->":
            pdf.add_page()
            i += 1
            continue
        if line.startswith("## "):
            title = line[3:].strip()
            recorded_toc.append((2, title, pdf.page_no()))
            pdf.add_heading(2, title)
            i += 1
            continue
        if line.startswith("### "):
            title = line[4:].strip()
            if pdf.get_y() > 252:
                pdf.add_page()
            recorded_toc.append((3, title, pdf.page_no()))
            pdf.add_heading(3, title)
            i += 1
            continue
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line)
        if img_match:
            caption, rel = img_match.groups()
            img_path = (REPORT_MD.parent / rel).resolve()
            pdf.add_figure(caption, img_path)
            i += 1
            continue
        if line.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i].rstrip("\r\n"))
                i += 1
            i += 1  # skip closing fence
            pdf.add_code_block(code_lines)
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
                pdf.add_plain_table(header, body)
            continue
        num_match = re.match(r"^(\d+\.\s+)(.+)$", line)
        if num_match:
            pdf.add_bullet(num_match.group(2), prefix=num_match.group(1))
            i += 1
            continue
        if line.startswith("- "):
            pdf.add_bullet(line[2:], prefix="- ")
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
        pdf.add_paragraph(" ".join(para_lines))

    return pdf, recorded_toc


def parse_and_build() -> None:
    lines = REPORT_MD.read_text(encoding="utf-8").splitlines()
    # Body starts on page 2 once ELC_Front.pdf page 1 is prepended, so shift Index numbers by +1
    _, toc_pass1 = render_document(lines, toc_entries=None)
    shifted_1 = [(lvl, title, pg + 1) for lvl, title, pg in toc_pass1]
    pdf, toc_pass2 = render_document(lines, toc_entries=shifted_1)
    if toc_pass1 != toc_pass2:
        shifted_2 = [(lvl, title, pg + 1) for lvl, title, pg in toc_pass2]
        pdf, toc_pass2 = render_document(lines, toc_entries=shifted_2)

    body_pdf = ROOT_DIR / "report" / "_body_tmp.pdf"
    pdf.output(str(body_pdf))

    front_pdf = ROOT_DIR / "report" / "ELC_Front.pdf"
    if front_pdf.exists():
        try:
            import pymupdf

            merged = pymupdf.open()
            front_doc = pymupdf.open(str(front_pdf))
            merged.insert_pdf(front_doc, from_page=0, to_page=0)
            body_doc = pymupdf.open(str(body_pdf))
            merged.insert_pdf(body_doc)
            merged.save(str(REPORT_PDF))
            total_pages = len(merged)
            merged.close()
            front_doc.close()
            body_doc.close()
            body_pdf.unlink(missing_ok=True)
        except ModuleNotFoundError:
            print(f"Saved body PDF -> {body_pdf} (run merge with pymupdf to prepend ELC_Front.pdf page 1)")
            total_pages = pdf.page_no() + 1
    else:
        body_pdf.replace(REPORT_PDF)
        total_pages = pdf.page_no()

    print(f"Built {REPORT_PDF} ({total_pages} pages, {REPORT_PDF.stat().st_size:,} bytes)")
    print("Index entries (with ELC_Front.pdf page 1):")
    for lvl, title, pg in toc_pass2:
        indent = "  " if lvl == 3 else ""
        print(f"  {indent}{title} ... p. {pg + 1}")


if __name__ == "__main__":
    parse_and_build()
