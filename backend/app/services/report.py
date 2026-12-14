from __future__ import annotations

from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_assessment_pdf(assessment_id: int, vehicle: dict[str, Any], detections: list[dict[str, Any]], cost: dict[str, Any]) -> bytes:
    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4, title=f"VDD Assessment {assessment_id}")
    styles = getSampleStyleSheet()
    styles["Title"].alignment = TA_CENTER
    story = [
        Paragraph("VDD Vehicle Damage Assessment", styles["Title"]),
        Spacer(1, 12),
        Paragraph(f"<b>Assessment ID:</b> #{assessment_id}", styles["Normal"]),
    ]
    vehicle_text = f"{vehicle.get('make', '-')} {vehicle.get('model', '-')} ({vehicle.get('year', '-')})"
    story += [Paragraph(f"<b>Vehicle:</b> {vehicle_text}", styles["Normal"]), Spacer(1, 8)]

    damage_rows = [["Damage", "Part", "Severity", "Confidence"]]
    for item in detections:
        damage_rows.append([
            item["damage_type"].replace("_", " ").title(),
            str(item.get("part") or "-").title(),
            str(item.get("severity") or "-").title(),
            f"{float(item['confidence']) * 100:.1f}%",
        ])
    if len(damage_rows) == 1:
        damage_rows.append(["No damage detected", "-", "-", "-"])
    damage_table = Table(damage_rows, repeatRows=1)
    damage_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E40AF")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [Paragraph("Detected Damage", styles["Heading2"]), damage_table, Spacer(1, 12)]

    cost_rows = [["Metric", "Amount (INR)"], ["Parts", f"{cost['parts_cost']:,.2f}"], ["Labour", f"{cost['labour_cost']:,.2f}"], ["Paint", f"{cost['paint_cost']:,.2f}"], ["GST (18%)", f"{cost['gst']:,.2f}"], ["Total", f"{cost['total']:,.2f}"], ["Estimated range", f"{cost['total_min']:,.2f} - {cost['total_max']:,.2f}"]]
    cost_table = Table(cost_rows)
    cost_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#059669")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    story += [Paragraph("Repair Cost Estimate", styles["Heading2"]), cost_table, Spacer(1, 12), Paragraph(cost["disclaimer"], styles["Italic"])]
    document.build(story)
    return buffer.getvalue()
