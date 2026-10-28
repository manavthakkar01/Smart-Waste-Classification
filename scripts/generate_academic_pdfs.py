"""
scripts/generate_academic_pdfs.py
Converts academic markdown documentation in docs/ into professional, publication-quality PDFs.

Documents generated:
1. docs/PROJECT_REPORT.pdf
2. docs/PRESENTATION_OUTLINE.pdf
3. docs/VIVA_QUESTIONS.pdf
4. docs/RESULTS_TEMPLATE.pdf
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas to dynamically compute and print 'Page X of Y'
    along with running headers and footers.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#555555"))

        # Header (pages > 1)
        if self._pageNumber > 1:
            header_text = getattr(self, "doc_title", "Smart Waste Classification — Academic Documentation")
            self.drawString(54, 11 * 72 - 36, header_text)
            self.setStrokeColor(colors.HexColor("#D0D7DE"))
            self.setLineWidth(0.5)
            self.line(54, 11 * 72 - 42, 8.5 * 72 - 54, 11 * 72 - 42)

        # Footer (all pages)
        footer_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(8.5 * 72 - 54, 36, footer_text)
        dept_text = "Department of CSE — Computer Vision Mini Project"
        self.drawString(54, 36, dept_text)
        self.setStrokeColor(colors.HexColor("#D0D7DE"))
        self.setLineWidth(0.5)
        self.line(54, 46, 8.5 * 72 - 54, 46)

        self.restoreState()


def clean_markdown_inline(text: str) -> str:
    """Convert common markdown inline syntax to ReportLab XML tags."""
    # Escape literal XML chars, but keep already formed tags
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;").replace(">", "&gt;")

    # Re-enable XML entities
    text = text.replace("&amp;lt;", "&lt;").replace("&amp;gt;", "&gt;")

    # Math syntax $...$ -> clean italic representation
    text = re.sub(r"\$([^\$]+)\$", r"<i>\1</i>", text)

    # Bold **text** or __text__
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.+?)__", r"<b>\1</b>", text)

    # Italic *text* or _text_
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"(?<!_)_(?!_)(.+?)(?<!_)_(?!_)", r"<i>\1</i>", text)

    # Inline code `code`
    text = re.sub(r"`([^`]+)`", r'<font name="Courier" color="#1A4731" size="8.5"><b>\1</b></font>', text)

    # Checkboxes [ ] and [x]
    text = text.replace("[ ]", "☐").replace("[x]", "☑").replace("[X]", "☑")

    # Links [anchor](url) -> anchor
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"<b>\1</b>", text)

    return text


def build_styles():
    styles = getSampleStyleSheet()

    # Custom styles
    styles.add(ParagraphStyle(
        name="DocTitle",
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1A4731"),
        alignment=TA_CENTER,
        spaceAfter=10,
    ))

    styles.add(ParagraphStyle(
        name="DocSubtitle",
        fontName="Helvetica",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#2D7A4F"),
        alignment=TA_CENTER,
        spaceAfter=20,
    ))

    styles.add(ParagraphStyle(
        name="H1_Custom",
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1A4731"),
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True,
    ))

    styles.add(ParagraphStyle(
        name="H2_Custom",
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#2D7A4F"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    ))

    styles.add(ParagraphStyle(
        name="H3_Custom",
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#333333"),
        spaceBefore=8,
        spaceAfter=3,
        keepWithNext=True,
    ))

    styles.add(ParagraphStyle(
        name="Body_Custom",
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#24292F"),
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    ))

    styles.add(ParagraphStyle(
        name="Bullet_Custom",
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#24292F"),
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=3,
    ))

    styles.add(ParagraphStyle(
        name="Blockquote_Custom",
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#4A5568"),
        leftIndent=15,
        rightIndent=15,
        spaceBefore=4,
        spaceAfter=6,
    ))

    styles.add(ParagraphStyle(
        name="TableCell",
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#24292F"),
    ))

    styles.add(ParagraphStyle(
        name="TableCellBold",
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#1A4731"),
    ))

    styles.add(ParagraphStyle(
        name="CodeBlock",
        fontName="Courier",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#1F2328"),
    ))

    return styles


def parse_markdown_to_flowables(md_content: str, styles, printable_width: float = 504.0) -> List:
    flowables = []
    lines = md_content.splitlines()

    in_code_block = False
    code_lines: List[str] = []

    in_table = False
    table_lines: List[str] = []

    def flush_table(tbl_lines: List[str]):
        if not tbl_lines:
            return
        # Parse markdown table
        rows = []
        for line in tbl_lines:
            # Skip separator line like |---|---|
            if re.match(r"^\|?\s*[-:]+[-| :]*\|?$", line.strip()):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            rows.append(cells)

        if not rows:
            return

        # Normalize column count
        col_count = max(len(r) for r in rows)
        if col_count == 0:
            return

        for r in rows:
            while len(r) < col_count:
                r.append("")

        # Create Table flowable with wrapped Paragraph cells
        col_w = printable_width / col_count
        # Special case: 2 columns table (e.g. title page or key-value)
        if col_count == 2:
            col_widths = [printable_width * 0.35, printable_width * 0.65]
        elif col_count == 4:
            col_widths = [printable_width * 0.28, printable_width * 0.24, printable_width * 0.24, printable_width * 0.24]
        elif col_count == 5:
            col_widths = [printable_width * 0.26, printable_width * 0.18, printable_width * 0.18, printable_width * 0.18, printable_width * 0.20]
        else:
            col_widths = [col_w] * col_count

        formatted_rows = []
        for i, row in enumerate(rows):
            formatted_row = []
            for cell in row:
                style = styles["TableCellBold"] if i == 0 else styles["TableCell"]
                formatted_row.append(Paragraph(clean_markdown_inline(cell), style))
            formatted_rows.append(formatted_row)

        tbl = Table(formatted_rows, colWidths=col_widths)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8F5E9")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1A4731")),
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D0D7DE")),
            ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#1A4731")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9FBF9")]),
        ]))
        flowables.append(Spacer(1, 4))
        flowables.append(tbl)
        flowables.append(Spacer(1, 6))

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Handle Code Blocks ```
        if stripped.startswith("```"):
            if in_code_block:
                # Flush code block
                in_code_block = False
                raw_code = "\n".join(code_lines)
                code_lines = []
                p_code = Preformatted(raw_code, styles["CodeBlock"])
                box = Table([[p_code]], colWidths=[printable_width])
                box.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F6F8FA")),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#D0D7DE")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]))
                flowables.append(Spacer(1, 3))
                flowables.append(box)
                flowables.append(Spacer(1, 5))
            else:
                if in_table:
                    flush_table(table_lines)
                    table_lines = []
                    in_table = False
                in_code_block = True
                code_lines = []
            i += 1
            continue

        if in_code_block:
            code_lines.append(line)
            i += 1
            continue

        # Handle Tables
        if "|" in stripped and (stripped.startswith("|") or stripped.endswith("|")):
            in_table = True
            table_lines.append(stripped)
            i += 1
            continue
        elif in_table:
            flush_table(table_lines)
            table_lines = []
            in_table = False

        # Blank line
        if not stripped:
            i += 1
            continue

        # Horizontal Rule
        if re.match(r"^(\*{3,}|-{3,}|_{3,})$", stripped):
            flowables.append(HRFlowable(
                width="100%", thickness=0.8, color=colors.HexColor("#2D7A4F"),
                spaceBefore=6, spaceAfter=8
            ))
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            title_text = clean_markdown_inline(stripped[2:])
            flowables.append(Paragraph(title_text, styles["DocTitle"]))
            i += 1
            continue

        if stripped.startswith("## "):
            h2_text = clean_markdown_inline(stripped[3:])
            # Clean separator above major sections
            flowables.append(Spacer(1, 6))
            flowables.append(Paragraph(h2_text, styles["H1_Custom"]))
            flowables.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#A5D6A7"), spaceBefore=2, spaceAfter=5))
            i += 1
            continue

        if stripped.startswith("### "):
            h3_text = clean_markdown_inline(stripped[4:])
            flowables.append(Paragraph(h3_text, styles["H2_Custom"]))
            i += 1
            continue

        if stripped.startswith("#### "):
            h4_text = clean_markdown_inline(stripped[5:])
            flowables.append(Paragraph(h4_text, styles["H3_Custom"]))
            i += 1
            continue

        # Blockquote >
        if stripped.startswith(">"):
            quote_text = clean_markdown_inline(stripped.lstrip("> "))
            p_quote = Paragraph(quote_text, styles["Blockquote_Custom"])
            box = Table([[p_quote]], colWidths=[printable_width])
            box.setStyle(TableStyle([
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, colors.HexColor("#2D7A4F")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0F8F4")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]))
            flowables.append(box)
            i += 1
            continue

        # Bullet lists (- or * or numbered 1.)
        bullet_match = re.match(r"^(\*|-|\d+\.)\s+(.+)$", stripped)
        if bullet_match:
            prefix = "•" if bullet_match.group(1) in ["*", "-"] else bullet_match.group(1)
            content = clean_markdown_inline(bullet_match.group(2))
            bullet_p = Paragraph(f"{prefix}  {content}", styles["Bullet_Custom"])
            flowables.append(bullet_p)
            i += 1
            continue

        # Normal paragraph
        p_text = clean_markdown_inline(stripped)
        flowables.append(Paragraph(p_text, styles["Body_Custom"]))
        i += 1

    if in_table:
        flush_table(table_lines)

    return flowables


def convert_markdown_to_pdf(md_path: Path, pdf_path: Path, doc_title: str):
    """Compile a single Markdown document into a styled PDF."""
    print(f"Generating: {pdf_path.name} from {md_path.name} ...")
    content = md_path.read_text(encoding="utf-8")

    # Document setup: Letter size with 54pt (0.75 in) margins
    margin = 54.0
    printable_width = 8.5 * 72 - 2 * margin  # 504 pt

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
    )

    styles = build_styles()
    flowables = parse_markdown_to_flowables(content, styles, printable_width)

    # Attach document title for running header
    def on_first_page(canvas_obj, document):
        canvas_obj.doc_title = doc_title

    def on_later_pages(canvas_obj, document):
        canvas_obj.doc_title = doc_title

    doc.build(
        flowables,
        canvasmaker=NumberedCanvas,
        onFirstPage=on_first_page,
        onLaterPages=on_later_pages,
    )
    print(f"  [SUCCESS] Created {pdf_path} ({pdf_path.stat().st_size // 1024} KB)")


def main():
    docs_dir = PROJECT_ROOT / "docs"
    targets = [
        ("PROJECT_REPORT.md", "PROJECT_REPORT.pdf", "Smart Waste Classification — Academic Project Report"),
        ("PRESENTATION_OUTLINE.md", "PRESENTATION_OUTLINE.pdf", "Smart Waste Classification — Presentation Outline"),
        ("VIVA_QUESTIONS.md", "VIVA_QUESTIONS.pdf", "Smart Waste Classification — Viva Questions & Answers"),
        ("RESULTS_TEMPLATE.md", "RESULTS_TEMPLATE.pdf", "Smart Waste Classification — Results Template"),
    ]

    print("=" * 60)
    print("  Smart Waste Classification — Academic PDF Generator")
    print("=" * 60)

    for md_name, pdf_name, title in targets:
        md_file = docs_dir / md_name
        pdf_file = docs_dir / pdf_name
        if not md_file.exists():
            print(f"  [SKIP] {md_file} not found.")
            continue
        convert_markdown_to_pdf(md_file, pdf_file, title)

    print("=" * 60)
    print("  All Academic PDFs generated successfully in docs/")
    print("=" * 60)


if __name__ == "__main__":
    main()
