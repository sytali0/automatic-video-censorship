"""Build docs/Project_Proposal.pdf from PROPOSAL.md with full Turkish UTF-8 support."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from fpdf import FPDF


ROOT = Path(__file__).resolve().parent.parent
INPUT_MD = ROOT / "PROPOSAL.md"
OUTPUT_PDF = ROOT / "docs" / "Project_Proposal.pdf"


FONT_CANDIDATES = [
    (
        Path(r"C:\Windows\Fonts\calibri.ttf"),
        Path(r"C:\Windows\Fonts\calibrib.ttf"),
        Path(r"C:\Windows\Fonts\calibrii.ttf"),
        Path(r"C:\Windows\Fonts\calibriz.ttf"),
    ),
    (
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\ariali.ttf"),
        Path(r"C:\Windows\Fonts\arialbi.ttf"),
    ),
    (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"),
    ),
]


def find_font_family() -> tuple[Path, Path, Path, Path]:
    for regular, bold, italic, bold_italic in FONT_CANDIDATES:
        if regular.exists() and bold.exists():
            return (
                regular,
                bold,
                italic if italic.exists() else regular,
                bold_italic if bold_italic.exists() else bold,
            )
    raise FileNotFoundError("No Unicode TrueType font with Turkish support found.")


def strip_inline_md(text: str) -> str:
    """Clean simple markdown tokens while keeping readable text."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text.strip()


class ProposalPDF(FPDF):
    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_margins(left=18, top=18, right=18)
        self.set_auto_page_break(auto=True, margin=18)
        self.alias_nb_pages()

        reg, bold, ital, bi = find_font_family()
        self.add_font("Body", "", str(reg))
        self.add_font("Body", "B", str(bold))
        self.add_font("Body", "I", str(ital))
        self.add_font("Body", "BI", str(bi))

        mono_candidates = [
            Path(r"C:\Windows\Fonts\consola.ttf"),
            Path(r"C:\Windows\Fonts\cour.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
        ]
        self.mono_font_name = "Body"
        for candidate in mono_candidates:
            if candidate.exists():
                self.add_font("Mono", "", str(candidate))
                self.mono_font_name = "Mono"
                break

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Body", "", 8.5)
        self.set_text_color(100, 108, 120)
        self.cell(
            0,
            6,
            "Automatic Video Censorship / Otomatik Video Sansürleme Sistemi  |  Project Proposal",
            align="L",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.set_draw_color(205, 212, 220)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_draw_color(220, 224, 230)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(1.5)
        self.set_font("Body", "", 8.5)
        self.set_text_color(110, 118, 130)
        self.cell(
            0,
            5,
            f"github.com/sytali0/automatic-video-censorship    |    Page {self.page_no()} / {{nb}}",
            align="C",
        )


def estimate_col_widths(rows: list[list[str]], total_width: float) -> list[float]:
    n_cols = len(rows[0])
    if n_cols == 2:
        return [total_width * 0.25, total_width * 0.75]
    if n_cols == 3:
        return [total_width * 0.34, total_width * 0.24, total_width * 0.42]
    max_lens = [max(len(strip_inline_md(r[c])) for r in rows) for c in range(n_cols)]
    total = sum(max_lens) or 1
    widths = [max(total_width * (m / total), total_width * 0.14) for m in max_lens]
    scale = total_width / sum(widths)
    return [w * scale for w in widths]


def render_table(pdf: ProposalPDF, raw_rows: list[list[str]]) -> None:
    if not raw_rows:
        return
    clean_rows = [[strip_inline_md(c) for c in row] for row in raw_rows]
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    col_widths = estimate_col_widths(clean_rows, usable_w)
    line_h = 4.6
    pad_x = 2.2
    pad_y = 1.8

    pdf.ln(1.5)
    for row_idx, row in enumerate(clean_rows):
        is_header = row_idx == 0
        pdf.set_font("Body", "B" if is_header else "", 9.0)

        # Compute wrapped line counts to keep row height uniform
        cell_lines: list[list[str]] = []
        max_lines = 1
        for col_idx, text in enumerate(row):
            max_text_w = col_widths[col_idx] - 2 * pad_x
            wrapped = pdf.multi_cell(
                max_text_w, line_h, text, dry_run=True, output="LINES"
            )
            if not wrapped:
                wrapped = [""]
            cell_lines.append(wrapped)
            max_lines = max(max_lines, len(wrapped))

        row_h = max_lines * line_h + 2 * pad_y
        if pdf.get_y() + row_h > pdf.h - pdf.b_margin:
            pdf.add_page()

        x_start = pdf.l_margin
        y_start = pdf.get_y()
        for col_idx, lines in enumerate(cell_lines):
            cw = col_widths[col_idx]
            if is_header:
                pdf.set_fill_color(32, 48, 72)
                pdf.set_text_color(255, 255, 255)
                pdf.set_draw_color(32, 48, 72)
            elif row_idx % 2 == 0:
                pdf.set_fill_color(244, 246, 250)
                pdf.set_text_color(32, 36, 44)
                pdf.set_draw_color(210, 216, 224)
            else:
                pdf.set_fill_color(255, 255, 255)
                pdf.set_text_color(32, 36, 44)
                pdf.set_draw_color(210, 216, 224)

            pdf.rect(x_start, y_start, cw, row_h, style="DF")
            pdf.set_xy(x_start + pad_x, y_start + pad_y)
            pdf.multi_cell(cw - 2 * pad_x, line_h, "\n".join(lines), border=0, align="L")
            x_start += cw
        pdf.set_xy(pdf.l_margin, y_start + row_h)

    pdf.ln(3.5)


def parse_table_block(lines: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
            continue
        rows.append(cells)
    return rows


def render_code_block(pdf: ProposalPDF, code_lines: Iterable[str]) -> None:
    lines = list(code_lines)
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    line_h = 3.7
    pad = 3.0
    block_h = len(lines) * line_h + 2 * pad

    if pdf.get_y() + block_h > pdf.h - pdf.b_margin:
        pdf.add_page()

    y0 = pdf.get_y()
    pdf.set_fill_color(245, 247, 250)
    pdf.set_draw_color(200, 208, 218)
    pdf.rect(pdf.l_margin, y0, usable_w, block_h, style="DF")

    pdf.set_font(pdf.mono_font_name, "", 7.3)
    pdf.set_text_color(30, 38, 48)
    pdf.set_xy(pdf.l_margin + pad, y0 + pad)
    for line in lines:
        pdf.cell(usable_w - 2 * pad, line_h, line, new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin + pad)
    pdf.set_xy(pdf.l_margin, y0 + block_h + 3.0)


def build_pdf(md_path: Path = INPUT_MD, out_path: Path = OUTPUT_PDF) -> Path:
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    pdf = ProposalPDF()
    pdf.add_page()

    # Subtle top accent bar on cover/first page
    pdf.set_fill_color(32, 48, 72)
    pdf.rect(0, 0, pdf.w, 6, style="F")
    pdf.ln(3)

    i = 0
    in_first_meta = True
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if not stripped:
            pdf.ln(1.8)
            i += 1
            continue

        # Code block (architecture diagram)
        if stripped.startswith("```"):
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # closing fence
            render_code_block(pdf, code_lines)
            continue

        # Table block
        if stripped.startswith("|"):
            tbl_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            rows = parse_table_block(tbl_lines)
            render_table(pdf, rows)
            continue

        # Horizontal rule
        if stripped == "---":
            if not in_first_meta:
                pdf.ln(1)
            pdf.set_draw_color(195, 204, 214)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(4)
            in_first_meta = False
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            title = strip_inline_md(stripped[2:])
            pdf.set_font("Body", "B", 18)
            pdf.set_text_color(24, 38, 60)
            pdf.multi_cell(0, 8.2, title, align="L")
            pdf.ln(1.5)
            i += 1
            continue

        if stripped.startswith("## "):
            heading = strip_inline_md(stripped[3:])
            if heading.startswith("Bölüm II:") and pdf.get_y() > 50:
                pdf.add_page()
            pdf.ln(2.5)
            pdf.set_font("Body", "B", 14)
            pdf.set_text_color(32, 48, 72)
            pdf.multi_cell(0, 7, heading, align="L")
            pdf.set_draw_color(32, 48, 72)
            pdf.line(pdf.l_margin, pdf.get_y() + 0.5, pdf.w - pdf.r_margin, pdf.get_y() + 0.5)
            pdf.ln(3.5)
            i += 1
            continue

        if stripped.startswith("### "):
            heading = strip_inline_md(stripped[4:])
            if pdf.get_y() > pdf.h - pdf.b_margin - 24:
                pdf.add_page()
            pdf.ln(2.0)
            pdf.set_font("Body", "B", 11.2)
            pdf.set_text_color(36, 54, 80)
            pdf.multi_cell(0, 6.0, heading, align="L")
            pdf.ln(0.8)
            i += 1
            continue

        if stripped.startswith("#### "):
            heading = strip_inline_md(stripped[5:])
            if pdf.get_y() > pdf.h - pdf.b_margin - 18:
                pdf.add_page()
            pdf.ln(1.2)
            pdf.set_font("Body", "B", 10.0)
            pdf.set_text_color(52, 66, 86)
            pdf.multi_cell(0, 5.4, heading, align="L")
            pdf.ln(0.4)
            i += 1
            continue

        # Bullet list
        if stripped.startswith("- "):
            bullet_text = strip_inline_md(stripped[2:])
            pdf.set_font("Body", "", 9.7)
            pdf.set_text_color(34, 38, 46)
            x0 = pdf.l_margin + 3.0
            pdf.set_x(x0)
            pdf.cell(3.2, 5.0, "-")
            pdf.multi_cell(pdf.w - pdf.r_margin - (x0 + 3.2), 5.0, bullet_text, align="L")
            pdf.ln(0.8)
            i += 1
            continue

        # Numbered list
        num_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if num_match:
            num, item_text = num_match.group(1), strip_inline_md(num_match.group(2))
            pdf.set_font("Body", "", 9.7)
            pdf.set_text_color(34, 38, 46)
            x0 = pdf.l_margin + 2.5
            pdf.set_x(x0)
            pdf.cell(5.5, 5.0, f"{num}.")
            pdf.multi_cell(pdf.w - pdf.r_margin - (x0 + 5.5), 5.0, item_text, align="L")
            pdf.ln(0.8)
            i += 1
            continue

        # Normal paragraph (bold subtitle line on cover)
        if in_first_meta and stripped.startswith("**") and stripped.endswith("**"):
            pdf.set_font("Body", "B", 11.5)
            pdf.set_text_color(72, 86, 108)
            pdf.multi_cell(0, 5.8, strip_inline_md(stripped), align="L")
            pdf.ln(1.5)
            i += 1
            continue

        para_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("- ")
                or nxt.startswith("|")
                or nxt.startswith("```")
                or nxt == "---"
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1

        para_text = strip_inline_md(" ".join(para_lines))
        pdf.set_font("Body", "", 9.8)
        pdf.set_text_color(34, 38, 46)
        pdf.multi_cell(0, 5.2, para_text, align="L")
        pdf.ln(1.6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
    return out_path


if __name__ == "__main__":
    result = build_pdf()
    print(f"Generated: {result} ({result.stat().st_size} bytes)")
