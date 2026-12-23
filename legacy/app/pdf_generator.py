"""
PneumoScan AI — Professional PDF Report Generator
Uses ReportLab to create hospital-grade diagnostic reports
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.lib.colors import HexColor, black, grey
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak
from reportlab.platypus import KeepTogether
from reportlab.lib import colors
from io import BytesIO
from datetime import datetime
from PIL import Image as PILImage
import os


def generate_pdf_report(
    image_path,
    patient_name,
    patient_age,
    patient_sex,
    patient_id,
    diagnosis,
    confidence,
    risk_level,
    inference_time
):
    """
    Generate a professional PDF diagnostic report.
    
    Args:
        image_path: Path to the chest X-ray image
        patient_name: Patient's full name
        patient_age: Patient's age
        patient_sex: Patient's sex
        patient_id: Patient ID (optional)
        diagnosis: "PNEUMONIA" or "NORMAL"
        confidence: Confidence score (0-1)
        risk_level: "Low", "Medium", or "High"
        inference_time: Inference time in seconds
    
    Returns:
        BytesIO object containing the PDF
    """
    
    # Create PDF in memory
    pdf_buffer = BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=letter,
        rightMargin=0.5*inch,
        leftMargin=0.5*inch,
        topMargin=0.5*inch,
        bottomMargin=0.5*inch,
    )
    
    # Container for PDF elements
    story = []
    
    # Get styles
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=HexColor('#0066CC'),
        spaceAfter=2,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    subtitle_style = ParagraphStyle(
        'CustomSubtitle',
        parent=styles['Normal'],
        fontSize=11,
        textColor=HexColor('#666666'),
        spaceAfter=8,
        alignment=TA_CENTER,
        fontName='Helvetica'
    )
    
    section_header_style = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontSize=13,
        textColor=HexColor('#003366'),
        spaceAfter=8,
        spaceBefore=10,
        fontName='Helvetica-Bold'
    )
    
    normal_style = ParagraphStyle(
        'Normal',
        parent=styles['Normal'],
        fontSize=10,
        textColor=black,
        spaceAfter=6,
        fontName='Helvetica'
    )
    
    label_style = ParagraphStyle(
        'Label',
        parent=styles['Normal'],
        fontSize=9,
        textColor=HexColor('#666666'),
        fontName='Helvetica'
    )
    
    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontSize=8,
        textColor=HexColor('#990000'),
        spaceAfter=4,
        alignment=TA_JUSTIFY,
        fontName='Helvetica'
    )
    
    # ========== HEADER ==========
    story.append(Paragraph("PneumoScan AI", title_style))
    story.append(Paragraph("AI-Based Chest X-ray Diagnostic Report", subtitle_style))
    
    # Report timestamp and info
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph(f"<b>Report Generated:</b> {timestamp}", normal_style))
    story.append(Spacer(1, 0.15*inch))
    
    # Horizontal line
    story.append(_create_separator_line())
    story.append(Spacer(1, 0.1*inch))
    
    # ========== PATIENT INFORMATION SECTION ==========
    story.append(Paragraph("PATIENT INFORMATION", section_header_style))
    
    patient_data = []
    patient_data.append([
        Paragraph("<b>Patient Name:</b>", label_style),
        Paragraph(patient_name if patient_name else "—", normal_style)
    ])
    patient_data.append([
        Paragraph("<b>Age:</b>", label_style),
        Paragraph(str(patient_age) if patient_age else "—", normal_style)
    ])
    patient_data.append([
        Paragraph("<b>Gender:</b>", label_style),
        Paragraph(patient_sex if patient_sex else "—", normal_style)
    ])
    if patient_id:
        patient_data.append([
            Paragraph("<b>Patient ID:</b>", label_style),
            Paragraph(patient_id, normal_style)
        ])
    
    patient_table = Table(patient_data, colWidths=[1.5*inch, 3.5*inch])
    patient_table.setStyle(TableStyle([
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LINEBELOW', (0, -1), (-1, -1), 0.5, HexColor('#CCCCCC')),
    ]))
    story.append(patient_table)
    story.append(Spacer(1, 0.15*inch))
    
    # ========== X-RAY IMAGE SECTION ==========
    story.append(Paragraph("ANALYZED CHEST X-RAY IMAGE", section_header_style))
    
    # Image handling with validation
    try:
        if os.path.exists(image_path):
            # Validate and resize image
            pil_img = PILImage.open(image_path)
            
            # Ensure RGB
            if pil_img.mode != 'RGB':
                pil_img = pil_img.convert('RGB')
            
            # Calculate aspect ratio and resize
            max_width = 4*inch
            max_height = 3*inch
            pil_img.thumbnail((max_width, max_height), PILImage.Resampling.LANCZOS)
            
            # Save resized image to temporary buffer
            img_buffer = BytesIO()
            pil_img.save(img_buffer, format='PNG')
            img_buffer.seek(0)
            
            # Add image centered
            img_obj = Image(img_buffer, width=pil_img.width*0.75, height=pil_img.height*0.75)
            
            # Create centered image table
            img_table = Table([[img_obj]], colWidths=[5*inch])
            img_table.setStyle(TableStyle([
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ]))
            story.append(img_table)
        else:
            story.append(Paragraph(
                "<font color='red'>[X-ray image not available]</font>",
                normal_style
            ))
    except Exception as e:
        story.append(Paragraph(
            f"<font color='red'>[Unable to load image: {str(e)}]</font>",
            normal_style
        ))
    
    story.append(Spacer(1, 0.1*inch))
    
    # ========== RESULT SUMMARY SECTION ==========
    story.append(Paragraph("DIAGNOSTIC SUMMARY", section_header_style))
    
    # Format confidence as percentage
    confidence_pct = round(confidence * 100, 2)
    
    # Diagnosis-specific color and messaging
    if diagnosis == "PNEUMONIA":
        diagnosis_color = "#CC0000"
        diagnosis_text = "⚠️ PNEUMONIA DETECTED"
    else:
        diagnosis_color = "#00AA00"
        diagnosis_text = "✓ NORMAL"
    
    result_data = [
        [
            Paragraph("<b>Diagnosis:</b>", label_style),
            Paragraph(f"<font color='{diagnosis_color}'><b>{diagnosis_text}</b></font>", normal_style)
        ],
        [
            Paragraph("<b>Confidence Score:</b>", label_style),
            Paragraph(f"<b>{confidence_pct}%</b>", normal_style)
        ],
        [
            Paragraph("<b>Risk Level:</b>", label_style),
            Paragraph(f"<b>{risk_level}</b>", normal_style)
        ],
        [
            Paragraph("<b>Inference Time:</b>", label_style),
            Paragraph(f"{inference_time}s", normal_style)
        ],
    ]
    
    result_table = Table(result_data, colWidths=[1.5*inch, 3.5*inch])
    result_table.setStyle(TableStyle([
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LINEBELOW', (0, -1), (-1, -1), 0.5, HexColor('#CCCCCC')),
        ('BACKGROUND', (0, 0), (0, -1), HexColor('#F5F5F5')),
    ]))
    story.append(result_table)
    story.append(Spacer(1, 0.15*inch))
    
    # ========== AI INTERPRETATION SECTION ==========
    story.append(Paragraph("AI INTERPRETATION", section_header_style))
    
    if diagnosis == "PNEUMONIA":
        interpretation = (
            f"The AI model detected radiographic patterns consistent with pneumonia with a confidence "
            f"score of {confidence_pct}%. The assigned risk level is <b>{risk_level}</b>. "
            f"Given these findings, <b>immediate medical evaluation by a qualified radiologist or physician is recommended</b>. "
            f"The patient should seek clinical assessment and appropriate diagnostic confirmation before treatment decisions are made."
        )
    else:
        interpretation = (
            f"The AI model analysis shows no significant pneumonia indicators in the chest radiograph, "
            f"with a normal confidence score of {confidence_pct}%. The lung fields appear clear and typical per AI analysis. "
            f"However, if the patient is experiencing respiratory symptoms, clinical evaluation is still recommended to rule out "
            f"other respiratory conditions or to confirm the absence of disease."
        )
    
    story.append(Paragraph(interpretation, normal_style))
    story.append(Spacer(1, 0.15*inch))
    
    # ========== DISCLAIMER SECTION ==========
    story.append(Paragraph("MEDICAL DISCLAIMER", section_header_style))
    
    disclaimer_text = (
        "<b>IMPORTANT:</b> This diagnostic report is generated by an AI model for research and educational purposes ONLY. "
        "It is <b>NOT a clinical diagnosis</b> and should <b>NOT</b> be used as the sole basis for medical decisions, treatment planning, "
        "or patient care. The AI analysis is a screening aid and must be reviewed and validated by a qualified, licensed radiologist or physician. "
        "All clinical decisions must be made by qualified healthcare professionals based on complete patient history, physical examination, "
        "and professional radiological interpretation. In case of any medical concerns, please consult a licensed healthcare provider immediately."
    )
    
    story.append(Paragraph(disclaimer_text, disclaimer_style))
    story.append(Spacer(1, 0.1*inch))
    
    # ========== FOOTER ==========
    story.append(_create_separator_line())
    footer_text = "PneumoScan AI v2.4 | CNN-based Pneumonia Detector | For Research & Educational Use Only"
    story.append(Paragraph(footer_text, ParagraphStyle(
        'Footer',
        parent=styles['Normal'],
        fontSize=8,
        textColor=HexColor('#999999'),
        alignment=TA_CENTER,
        fontName='Helvetica'
    )))
    
    # Build PDF
    doc.build(story)
    
    # Reset buffer position
    pdf_buffer.seek(0)
    return pdf_buffer


def _create_separator_line():
    """Create a horizontal separator line."""
    from reportlab.platypus import PageTemplate, Frame
    from reportlab.pdfgen import canvas as pdfcanvas
    
    # Simple spacer with visual separator
    data = [['_' * 80]]
    t = Table(data, colWidths=[5*inch])
    t.setStyle(TableStyle([
        ('LINEBELOW', (0, 0), (-1, -1), 1, HexColor('#CCCCCC')),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 0),
        ('TOPPADDING', (0, 0), (-1, -1), 2),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    return t
