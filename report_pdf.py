"""One-page Hebrew (RTL) PDF report for the garage: fpdf2 with HarfBuzz text shaping."""
from datetime import date
from pathlib import Path

from fpdf import FPDF

FONTS = Path(__file__).parent / "fonts"


def build_pdf(car: str, problem: str, report: str, day: date | None = None) -> bytes:
    """Render the report, shrinking the font until everything fits on one A4 page."""
    for size in (11, 10, 9, 8, 7):
        pdf = _render(car, problem, report, day or date.today(), size)
        if pdf.page_no() == 1:
            break
    return bytes(pdf.output())


def _render(car: str, problem: str, report: str, day: date, size: float) -> FPDF:
    pdf = FPDF(format="A4")
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_font("Noto", "", FONTS / "NotoSansHebrew-Regular.ttf")
    pdf.add_font("Noto", "B", FONTS / "NotoSansHebrew-Bold.ttf")
    pdf.set_text_shaping(use_shaping_engine=True, direction="rtl")
    pdf.add_page()

    def write(text: str, style: str = "", scale: float = 1.0, space_before: float = 0) -> None:
        pdf.ln(space_before)
        pdf.set_font("Noto", style, size * scale)
        pdf.multi_cell(0, size * scale * 0.5, text, align="R", new_x="LMARGIN", new_y="NEXT")

    write("דוח אבחון ראשוני למוסך", "B", 1.6)
    write(f"תאריך: {day:%d/%m/%Y}", space_before=2)
    write(f"רכב: {car}")
    for line in f"\n## תיאור התקלה\n{problem}\n\n{report}".splitlines():
        line = line.strip().replace("**", "")
        if line.startswith("#"):
            write(line.lstrip("#").strip(), "B", 1.15, space_before=size * 0.2)
        elif line.startswith(("- ", "* ")):
            write("• " + line[2:])
        elif line:
            write(line)
        else:  # blank line = paragraph break
            pdf.ln(size * 0.2)
    return pdf
