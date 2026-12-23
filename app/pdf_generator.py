"""PDF summary of one analysis, built with ReportLab."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK, MUTED, LINE = HexColor("#13233a"), HexColor("#5b6b80"), HexColor("#d9e0e8")
WIDTH = A4[0] - 36 * mm - 12  # page margins, and the 6 pt padding ReportLab adds on each side

TITLE = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=INK)
HEADING = ParagraphStyle("heading", fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=INK,
                         spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.5, leading=14, textColor=INK)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.5, leading=12, textColor=MUTED)

DISCLAIMER = (
    "PneumoScan is a research and education tool. It is not a medical device, and this summary is not a "
    "diagnosis. Do not use it to make or delay any decision about care. A qualified clinician must "
    "interpret the radiograph."
)


def _picture(jpeg: bytes, width: float) -> Image:
    picture = Image(io.BytesIO(jpeg))
    scale = min(width / picture.imageWidth, 75 * mm / picture.imageHeight)
    picture.drawWidth, picture.drawHeight = picture.imageWidth * scale, picture.imageHeight * scale
    return picture


def build_report(result: dict[str, Any], details: dict[str, str]) -> io.BytesIO:
    """Create the PDF from a stored prediction. `details` holds optional user text."""
    outcome = "Uncertain" if result["uncertain"] else result["label"].title()
    low, high = result["uncertain_band"]
    rows = [
        ("Model output", outcome),
        ("Pneumonia probability", f"{result['probabilities']['PNEUMONIA']:.1%}"),
        ("Normal probability", f"{result['probabilities']['NORMAL']:.1%}"),
        ("Decision threshold", f"{result['threshold']:.1%} (uncertain between {low:.1%} and {high:.1%})"),
        ("Model", result["model"]),
        ("Created", datetime.now().strftime("%Y-%m-%d %H:%M")),
    ]
    if details.get("reference"):
        rows.insert(0, ("Reference", details["reference"]))
    if details.get("notes"):
        rows.append(("Notes", details["notes"]))
    table = Table([[Paragraph(escape(k), SMALL), Paragraph(escape(v), BODY)] for k, v in rows],
                  colWidths=[45 * mm, WIDTH - 45 * mm])
    table.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    half = WIDTH / 2
    pictures = Table(
        [[_picture(result["original"], half - 4 * mm), _picture(result["overlay"], half - 4 * mm)],
         [Paragraph("Uploaded image", SMALL), Paragraph("Grad-CAM overlay", SMALL)]],
        colWidths=[half, half],
    )
    pictures.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))

    story = [
        Paragraph("PneumoScan analysis summary", TITLE),
        Paragraph("Automated image classification for research and education", SMALL),
        Spacer(1, 4 * mm), HRFlowable(width="100%", color=LINE), Spacer(1, 2 * mm),
        table, Spacer(1, 6 * mm), pictures,
        Paragraph("What influenced the model", HEADING),
        Paragraph(escape(result["explanation"]["summary"]), BODY),
        Paragraph("Grad-CAM shows where the model looked. It does not show medical reasoning, and a "
                  "plausible heatmap does not make the output correct.", SMALL),
    ]
    if result["warnings"]:
        story += [Paragraph("Warnings", HEADING), *[Paragraph(escape(w), BODY) for w in result["warnings"]]]
    story += [Paragraph("Responsible use", HEADING), Paragraph(DISCLAIMER, BODY)]

    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                      bottomMargin=16 * mm, title="PneumoScan analysis summary").build(story)
    buffer.seek(0)
    return buffer
