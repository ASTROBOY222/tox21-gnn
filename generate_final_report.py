"""
Final PDF Report Generator for Tox21 GNN Project
Author: Utkarsh Priye
"""

import json
import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib import colors
from reportlab.lib.units import inch

# ----------------- Load Metrics -----------------
def load_metrics(file_path="results/model_metrics.json"):
    """Load REAL metrics from your training output."""
    with open(file_path, "r") as f:
        return json.load(f)

# ----------------- Generate PDF -----------------
def generate_final_report(output="AI_Drug_Discovery_Final_Report_1.pdf"):
    metrics = load_metrics()     # ← LOAD REAL DATA

    doc = SimpleDocTemplate(output, pagesize=A4,
                            rightMargin=50, leftMargin=50,
                            topMargin=60, bottomMargin=40)

    styles = getSampleStyleSheet()
    heading = ParagraphStyle('HeadingStyle',
                             parent=styles['Heading2'],
                             fontSize=14, textColor=colors.darkblue)
    title_style = ParagraphStyle('Title', parent=styles['Heading1'],
                                 alignment=TA_CENTER, fontSize=20,
                                 textColor=colors.darkblue)
    normal = ParagraphStyle('NormalCustom',
                            parent=styles['Normal'],
                            alignment=TA_JUSTIFY,
                            fontSize=11, leading=16)

    story = []   # PDF contents
    spacer = Spacer(1, 0.3 * inch)

    # ---------------- Cover Page ----------------
    story.append(Paragraph("AI-Powered Drug Discovery Project Report", title_style))
    story.append(Paragraph("Predicting Molecular Toxicity using Graph Neural Networks", heading))
    story.append(spacer)

    team_info = f"""
    <b>Team Members:</b><br/>
    Utkarsh Priye – ENG22CS0602<br/>
    Vaishnavi Kumari – ENG22CS0494<br/>
    Arushi G H – ENG22CS0531<br/>
    Tenzin Kalden – ENG22CS0485<br/><br/>
    <b>Supervisor:</b> Dr. Kumar Dilip<br/>
    <b>Generated:</b> {datetime.now().strftime("%B %d, %Y")}
    """
    story.append(Paragraph(team_info, normal))
    story.append(spacer)

    # ---------------- Executive Summary ----------------
    story.append(Paragraph("1. Executive Summary", heading))
    story.append(Paragraph(
        f"""
        The GNN model achieved a <b>mean AUC of {metrics['mean_auc']}</b> and a 
        <b>best assay AUC of {metrics['best_auc']}</b>. A total of 
        <b>{metrics['molecular_graphs']} molecular graphs</b> were processed.
        This strongly supports the applicability of <b>AI in drug toxicity prediction.</b>
        """, normal))
    story.append(spacer)

    # ---------------- Summary Table ----------------
    table_data = [
        ["Mean AUC", metrics["mean_auc"]],
        ["Best AUC", metrics["best_auc"]],
        ["Molecular Graphs", metrics["molecular_graphs"]],
        ["Training Time", metrics["training_time"]],
    ]
    table = Table(table_data, colWidths=[2.5*inch, 2.5*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.darkblue),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('GRID', (0,0), (-1,-1), 1, colors.black),
        ('ALIGN', (0,0), (-1,-1), 'CENTER')
    ]))
    story.append(Paragraph("Model Summary", heading))
    story.append(table)
    story.append(spacer)

    # ---------------- Assay Table (Real Data) ----------------
    assay_table_data = [["Assay", "AUC"]] + [
        [assay, auc] for assay, auc in metrics["assay_auc"].items()
    ]
    assay_table = Table(assay_table_data)
    assay_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.darkblue),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('GRID', (0,0), (-1,-1), 1, colors.black)
    ]))
    story.append(Paragraph("Per-Assay Results", heading))
    story.append(assay_table)
    story.append(spacer)

    # ---------------- Insert Real Images ----------------
    img_folder = "results/"   # relative path (recommended)

    images = [
        ("auc_barplot.png", "Test AUC per Assay"),
        ("roc_curves.png", "ROC Curves (Test Set)"),
        ("loss_curves.png", "Training vs Validation Loss"),
        ("val_auc_curve.png", "Validation ROC-AUC over Epochs"),
        ("relation_graph_high_quality.png", "Compound-Assay Relation Graph")
    ]

    for img_name, caption in images:
        story.append(Paragraph(caption, heading))
        img_path = img_folder + img_name
        if os.path.exists(img_path):
            story.append(Image(img_path, width=5.5*inch, height=4.3*inch))
        else:
            story.append(Paragraph(f"⚠ Image Not Found: {img_name}", normal))
        story.append(spacer)

    # ---------------- Conclusion ----------------
    story.append(Paragraph("Conclusion", heading))
    story.append(Paragraph("""
    This GNN-based system demonstrates real potential for toxicity prediction 
    and drug discovery. It provides a computational foundation to assist 
    pharmaceutical research and reduce experimental costs.
    """, normal))

    doc.build(story)
    print(f"📄 Final Report Generated: {output}")

# ---------------- Run ----------------
if __name__ == "__main__":
    generate_final_report()
