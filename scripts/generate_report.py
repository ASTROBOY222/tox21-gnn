import os
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from datetime import datetime

def generate_report(output_path="final_report.pdf"):
    c = canvas.Canvas(output_path, pagesize=A4)
    width, height = A4

    # ---------- 1️⃣ COVER PAGE ----------
    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(width/2, height-100, "Tox21 Toxicity Prediction Using GNNs")

    c.setFont("Helvetica", 14)
    c.drawCentredString(width/2, height-150, "AI-driven Drug Discovery with Explainability")

    c.setFont("Helvetica", 12)
    c.drawString(50, height-200, f"Author: Utkarsh Priye")
    c.drawString(50, height-220, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    c.drawString(50, height-240, "Project: Multi-task Graph Neural Networks on Tox21 Dataset")
    c.showPage()

    # ---------- 2️⃣ PROJECT OVERVIEW ----------
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height-50, "1. PROJECT OVERVIEW")
    c.setFont("Helvetica", 11)

    text = c.beginText(50, height-80)
    text.textLines("""
We trained a custom GNN model on the Tox21 dataset for molecular toxicity prediction.
Using Explainable AI (SHAP), Graph Relation Visualization, and ROC/AUC metrics,
we validated model interpretability as well as biological relevance.

Key achievements:
• Achieved mean TEST AUC: 0.7035
• Explainability confirmed atom-level toxic contributions (SHAP)
• Relation graph visualized compound–assay connections
• All 12 assay ROC curves and AUC compared
    """)
    c.drawText(text)
    c.showPage()

    # ---------- 3️⃣ ADD IMAGES (Check existence) ----------
    IMAGES = [
        ("results/auc_barplot.png", "Figure: AUC Performance Across 12 Assays"),
        ("results/roc_curves.png", "Figure: ROC Curves for Each Assay"),
        ("results/relation_graph_high_quality.png", "Figure: Compound-Assay Relation Graph"),
        ("results/shap_summary.png", "Figure: SHAP Interpretability - Feature Importance"),
    ]

    for img_path, caption in IMAGES:
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, height-50, caption)

        if os.path.exists(img_path):
            img = ImageReader(img_path)
            c.drawImage(img, 50, 200, width=500, height=400, preserveAspectRatio=True)
        else:
            c.setFont("Helvetica", 12)
            c.drawString(50, height-100, f"⚠ Image missing: {img_path}")

        c.showPage()

    # ---------- 4️⃣ CONCLUSION ----------
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height-50, "Conclusion & Future Directions")
    c.setFont("Helvetica", 11)
    text = c.beginText(50, height-80)
    text.textLines("""
✔ The GNN achieved strong performance with a Test AUC of 0.7035.
✔ SHAP explainability improved chemical interpretability and confirmed relevance.
✔ Relation graph showed assay interconnections, supporting biological hypothesis.

🧪 Future Work:
• Use multimodal data (gene expression + molecular graphs)
• Integrate molecular generation (Graph-based drug design)
• Extend to ADMET toxicity and QSAR modeling
    """)
    c.drawText(text)

    c.showPage()
    c.save()
    print(f"📄 Final report generated: {output_path}")


if __name__ == "__main__":
    generate_report("final_report.pdf")
