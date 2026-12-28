"""Build report/ELC_Final_Report.pdf from report/ELC_Report_Draft.md using fpdf2.

Run:
    python scripts/build_report_pdf.py
"""

from __future__ import annotations

from pathlib import Path
import re
import sys

from fpdf import FPDF
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORT_MD = ROOT_DIR / "report" / "ELC_Report_Draft.md"
REPORT_PDF = ROOT_DIR / "report" / "ELC_Final_Report.pdf"

# Replace Unicode characters unsupported by built-in Helvetica cleanly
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
    """Strip markdown inline formatting and replace non-latin-1 characters safely."""
    t = text
    for k, v in CHAR_MAP.items():
        t = t.replace(k, v)
    t = re.sub(r"\$([^$]+)\$", r"\1", t)
    t = t.replace("\\chi^2", "chi^2")
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    return t.encode("latin-1", "replace").decode("latin-1")


class ReportPDF(FPDF):
    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 6, "Real-Time Data Analysis (ELC Assessment)  |  SubGroup 3P13", align="L")
        self.ln(8)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def add_heading(self, level: int, text: str) -> None:
        clean = sanitize(text)
        if level == 1:
            self.set_font("Helvetica", "B", 20)
            self.set_text_color(15, 23, 42)
            self.multi_cell(0, 10, clean)
            self.set_draw_color(15, 118, 110)
            self.set_line_width(0.8)
            self.line(self.l_margin, self.get_y() + 2, self.w - self.r_margin, self.get_y() + 2)
            self.ln(6)
        elif level == 2:
            if self.get_y() > 245:
                self.add_page()
            self.ln(3)
            self.set_font("Helvetica", "B", 14)
            self.set_text_color(15, 118, 110)
            self.multi_cell(0, 8, clean)
            self.ln(1.5)
        else:
            if self.get_y() > 255:
                self.add_page()
            self.ln(2)
            self.set_font("Helvetica", "B", 11)
            self.set_text_color(30, 41, 59)
            self.multi_cell(0, 6.5, clean)
            self.ln(1)

    def add_paragraph(self, text: str) -> None:
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(30, 41, 59)
        self.multi_cell(0, 5.2, sanitize(text), align="L")
        self.ln(2)

    def add_bullet(self, text: str) -> None:
        self.set_font("Helvetica", "", 9.3)
        self.set_text_color(30, 41, 59)
        self.set_x(self.l_margin + 4)
        self.multi_cell(self.epw - 4, 5.0, "- " + sanitize(text), align="L")
        self.ln(0.8)

    def add_table(self, header: list[str], rows: list[list[str]]) -> None:
        n_cols = len(header)
        if n_cols == 0:
            return
        # Ensure every column is wide enough for its longest header word without mid-word breaks
        col_weights = []
        for i, h in enumerate(header):
            h_clean = sanitize(h)
            longest_hdr_word = max((len(w) for w in h_clean.split()), default=4)
            max_body = max((len(sanitize(r[i])) for r in rows if i < len(r)), default=4)
            col_weights.append(max(longest_hdr_word + 3, min(40, max(len(h_clean), max_body))))
        total_w = sum(col_weights)
        col_widths = [self.epw * (w / total_w) for w in col_weights]

        if self.get_y() > 235:
            self.add_page()

        # Header row
        self.set_fill_color(241, 245, 249)
        self.set_text_color(15, 23, 42)
        self.set_draw_color(203, 213, 225)
        self.set_line_width(0.25)
        self.set_font("Helvetica", "B", 8.2)
        with self.table(
            col_widths=col_widths,
            text_align="LEFT",
            line_height=5.0,
            padding=1.8,
            borders_layout="HORIZONTAL_LINES",
        ) as table:
            hdr_row = table.row()
            for cell_txt in header:
                hdr_row.cell(sanitize(cell_txt))
            self.set_font("Helvetica", "", 8.0)
            self.set_text_color(30, 41, 59)
            for row_vals in rows:
                t_row = table.row()
                for idx in range(n_cols):
                    val = row_vals[idx] if idx < len(row_vals) else ""
                    t_row.cell(sanitize(val))
        self.ln(3)

    def add_figure(self, caption: str, img_path: Path) -> None:
        if not img_path.exists():
            raise FileNotFoundError(f"Missing report image: {img_path}")
        with Image.open(img_path) as im:
            iw, ih = im.size
        max_w = self.epw
        max_h = 108.0
        scale = min(max_w / iw, max_h / ih)
        draw_w = iw * scale
        draw_h = ih * scale

        if self.get_y() + draw_h + 12 > self.h - self.b_margin:
            self.add_page()

        x_pos = self.l_margin + (self.epw - draw_w) / 2.0
        self.image(str(img_path), x=x_pos, y=self.get_y(), w=draw_w, h=draw_h)
        self.ln(draw_h + 1.5)
        self.set_font("Helvetica", "I", 8.3)
        self.set_text_color(100, 116, 139)
        self.multi_cell(0, 4.5, f"Figure: {sanitize(caption)}", align="C")
        self.ln(3)


def parse_and_build() -> None:
    lines = REPORT_MD.read_text(encoding="utf-8").splitlines()
    pdf = ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(15, 16, 15)
    pdf.add_page()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if "page-break-after" in line:
            pdf.add_page()
            i += 1
            continue
        if line.startswith("# "):
            pdf.add_heading(1, line[2:].strip())
            i += 1
            continue
        if line.startswith("## "):
            pdf.add_heading(2, line[3:].strip())
            i += 1
            continue
        if line.startswith("### "):
            pdf.add_heading(3, line[4:].strip())
            i += 1
            continue
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line)
        if img_match:
            caption, rel = img_match.groups()
            img_path = (REPORT_MD.parent / rel).resolve()
            pdf.add_figure(caption, img_path)
            i += 1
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
                pdf.add_table(header, body)
            continue
        if line.startswith("- ") or re.match(r"^\d+\.\s+", line):
            txt = re.sub(r"^(?:-\s+|\d+\.\s+)", "", line)
            pdf.add_bullet(txt)
            i += 1
            continue

        # Collect contiguous paragraph lines
        para_lines = [line]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith("#") or nxt.startswith("|")
                    or nxt.startswith("- ") or nxt.startswith("![")
                    or "page-break-after" in nxt or re.match(r"^\d+\.\s+", nxt)):
                break
            para_lines.append(nxt)
            i += 1
        pdf.add_paragraph(" ".join(para_lines))

    REPORT_PDF.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(REPORT_PDF))
    print(f"Built {REPORT_PDF} ({pdf.page_no()} pages, {REPORT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parse_and_build()
