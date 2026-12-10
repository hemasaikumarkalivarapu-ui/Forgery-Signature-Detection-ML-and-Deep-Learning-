from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports/final_report"
FIG_DIR = REPORT_DIR / "figures"
DOCX_PATH = REPORT_DIR / "Signature_Forgery_Detection_Project_Report.docx"


def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
    return h


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = str(h)
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.5)
    doc.add_paragraph()


def add_code_block(doc, title, filepath):
    doc.add_paragraph().add_run(title).bold = True
    code_text = Path(filepath).read_text(encoding="utf-8")
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.2)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(code_text)
    run.font.name = "Consolas"
    run.font.size = Pt(7.5)


def main():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # Title Page
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("\n\nWRITER-AWARE SIGNATURE FORGERY DETECTION\nUSING DEEP METRIC LEARNING\n")
    r.bold = True
    r.font.size = Pt(22)
    r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sr = sub.add_run(
        "Comprehensive Project Report\n"
        "Siamese Convolutional & ResNet Architectures | Enrollment-Based Verification | Streamlit Deployment\n\n"
        "Dataset: CEDAR Offline Signatures (55 Writers, 2,640 Images)\n"
        "Best Performance: 98.23% Accuracy | 0.9974 ROC-AUC | 1.48% FAR | 99.90% 3-Zone Auto Accuracy"
    )
    sr.font.size = Pt(12)
    doc.add_page_break()

    # 1. Accuracy Graph
    add_heading(doc, "1. Accuracy Graph", level=1)
    doc.add_paragraph(
        "The figure below compares Overall Accuracy, Genuine Acceptance Rate, Skilled Forgery Rejection Rate, "
        "and Cross-Writer Impostor Rejection Rate across all four model iterations (V1 through V4) evaluated "
        "on 11 strictly unseen CEDAR test writers (2,200 enrollment queries: 176 genuine, 264 forged, 1,760 impostors)."
    )
    doc.add_picture(str(FIG_DIR / "accuracy_comparison.png"), width=Inches(6.2))
    add_table(
        doc,
        ["Model", "Overall Acc", "Balanced Acc", "ROC-AUC", "Genuine Acc", "Forged Rej", "Impostor Rej"],
        [
            ["V1 (4-Block CNN)", "94.14%", "—", "—", "76.14%", "100.00%", "95.06%"],
            ["V2 (4-Block CNN + Val)", "93.36%", "84.98%", "0.9616", "75.00%", "100.00%", "94.20%"],
            ["V3 (ResNet-18 + Batch-Hard)", "96.23%", "96.13%", "0.9927", "96.02%", "98.11%", "95.97%"],
            ["V4 (ResNet-34 + TTA)", "98.23%", "96.70%", "0.9974", "94.89%", "96.21%", "98.86%"],
        ],
    )

    # 2. Confusion Matrix
    add_heading(doc, "2. Confusion Matrix", level=1)
    doc.add_paragraph(
        "Confusion matrices for V3 (ResNet-18) and V4 (ResNet-34 + TTA) on the 2,200 unseen test queries "
        "(2,024 negative queries [forged + impostor] and 176 positive queries [genuine]):"
    )
    doc.add_picture(str(FIG_DIR / "confusion_matrices.png"), width=Inches(6.2))
    add_table(
        doc,
        ["Model", "True Negatives (TN)", "False Positives (FP)", "False Negatives (FN)", "True Positives (TP)", "FAR", "FRR"],
        [
            ["V3 (ResNet-18)", "1,948", "76", "7", "169", "3.75%", "3.98%"],
            ["V4 (ResNet-34 + TTA)", "1,994", "30", "9", "167", "1.48%", "5.11%"],
        ],
    )

    # 3. Error vs Loss
    add_heading(doc, "3. Error vs. Loss Analysis", level=1)
    doc.add_paragraph(
        "The plot below illustrates the relationship between pair-level validation Contrastive Loss and "
        "enrollment-level validation balanced error rate ((1 - Balanced Accuracy) * 100%) across epochs 1–13 in V2. "
        "As validation loss climbs from 0.0673 (Epoch 1) to 0.1927 (Epoch 13), balanced error rises from "
        "10.36% to 28.24%, confirming that rising validation loss directly translates into degraded unseen-writer verification."
    )
    doc.add_picture(str(FIG_DIR / "error_vs_loss.png"), width=Inches(6.0))

    # 4. Training vs Validation Plot
    add_heading(doc, "4. Training vs. Validation Plot", level=1)
    doc.add_paragraph(
        "In V1/V2 (custom 4-block CNN trained from scratch without augmentation on 33 writers), training loss "
        "dropped from 0.0999 (Epoch 1) to 0.0097 (Epoch 13), while validation loss increased monotonically after "
        "Epoch 1 (0.0673 -> 0.1927). This classic overfitting motivated V3/V4's pretrained ResNet backbones, "
        "signature-safe affine/contrast augmentation, and online Batch-Hard Triplet mining."
    )
    doc.add_picture(str(FIG_DIR / "training_vs_validation.png"), width=Inches(6.0))

    # 5. Deep Learning
    add_heading(doc, "5. Deep Learning Architecture & Metric Learning", level=1)
    doc.add_paragraph(
        "• Baseline (V1/V2 — SignatureCNN): A 4-block convolutional network (32->64->128->256 channels, BatchNorm, "
        "ReLU, MaxPool, AdaptiveAvgPool(4x4), Dropout 0.3) mapping 224x224 grayscale images to L2-normalized 256-D "
        "embeddings, trained with margin-based Contrastive Loss (margin=1.0).\n"
        "• Upgraded (V3/V4 — SignatureResNet): Pretrained ResNet-18 (V3) and ResNet-34 (V4) adapted for 1-channel "
        "grayscale input by averaging pretrained RGB conv1 weights, followed by a 512->512->256 projection head "
        "with BatchNorm, ReLU, Dropout(0.4), and L2 normalization.\n"
        "• Online Batch-Hard Triplet Loss: Samples balanced writer batches (11 writers x [8 genuine + 8 forged]) and "
        "mines the hardest genuine positive and hardest negative (across both skilled forgeries and cross-writer impostors) "
        "on every step, plus 3-angle Test-Time Augmentation (0°, -3°, +3°) in V4."
    )

    # 6. Machine Learning
    add_heading(doc, "6. Machine Learning & Metric-Space Calibration", level=1)
    doc.add_paragraph(
        "While deep networks extract 256-D embeddings, the verification decision engine applies classical machine "
        "learning and statistical calibration:\n"
        "• Centroid Prototype Modeling: Computes the L2-normalized centroid of each user's 8 enrolled genuine "
        "embeddings in SQLite and scores queries via Euclidean distance.\n"
        "• Constrained Threshold Optimization: Sweeps candidate decision boundaries on the 11 validation writers "
        "to maximize Genuine Acceptance subject to dual security constraints (Impostor FAR <= 5% and Forgery FAR <= 5%).\n"
        "• ROC-AUC & 3-Zone Confidence Triage: Evaluates threshold-independent separability (0.9974 ROC-AUC in V4) "
        "and partitions decisions into Auto-Accept, Human Review, and Auto-Reject bands (99.90% automated accuracy on 92.86% of queries)."
    )

    # 7. Comparison with Other Methods
    add_heading(doc, "7. Comparison With Other Methods", level=1)
    add_table(
        doc,
        ["Approach", "Writer-Independent?", "Forged/Impostor Separation", "Key Limitation / Strength"],
        [
            ["Handcrafted ML (HOG / GLCM + SVM)", "Limited", "Moderate", "Struggles with skilled forgeries & stroke scale variation"],
            ["Fixed-Class CNN Classifier", "No (retrain per user)", "N/A", "Cannot enroll new users without retraining the network"],
            ["V1/V2 Custom Siamese CNN", "Yes (8-ref)", "100% forged rej, 24-25% FRR", "Overfits 33 training writers at Epoch 1"],
            ["V3 ResNet-18 + Batch-Hard (Ours)", "Yes (8-ref)", "98.11% forged, 96.02% gen", "Best single-pass genuine acceptance (3.98% FRR)"],
            ["V4 ResNet-34 + TTA (Ours)", "Yes (8-ref)", "98.86% imp, 98.23% overall", "Highest overall accuracy (98.23%) & ROC-AUC (0.9974)"],
        ],
    )

    # 8-11: Parameter Variations from parameter_ablation.csv
    ab_path = REPORT_DIR / "parameter_ablation.csv"
    ab_df = pd.read_csv(ab_path)

    for sec_num, study_name, title_txt, desc in [
        (8, "Learning Rate", "8. Learning Rate Parameter Variation",
         "Controlled ablation on SiameseCNN (224x224, batch size 16, 4 epochs) varying Adam learning rate:"),
        (9, "Image Size", "9. Image Size Parameter Variation",
         "Controlled ablation (lr=1e-4, batch size 16, 4 epochs) varying input spatial resolution:"),
        (10, "Epochs", "10. Number of Epochs Parameter Variation",
         "Controlled ablation (224x224, lr=1e-4, batch size 16) varying training duration (complemented by V2's 13-epoch early-stopping log):"),
        (11, "Batch Size", "11. Batch Size Parameter Variation",
         "Controlled ablation (224x224, lr=1e-4, 4 epochs) varying mini-batch size:"),
    ]:
        add_heading(doc, title_txt, level=1)
        doc.add_paragraph(desc)
        sub_df = ab_df[ab_df["study"] == study_name]
        add_table(
            doc,
            ["Parameter Value", "Validation Loss", "Validation ROC-AUC", "Validation Best Acc (%)"],
            sub_df[["value", "val_loss", "val_auc", "val_acc_%"]].values.tolist(),
        )

    # 12. References
    add_heading(doc, "12. References", level=1)
    refs = [
        "[1] Kalera, M. K., Srihari, S., & Xu, A. (2004). Offline signature verification and identification using distance statistics. IJPRAI, 18(7), 1339–1360. (CEDAR Dataset).",
        "[2] Bromley, J., Guyon, I., LeCun, Y., Säckinger, E., & Shah, R. (1993). Signature verification using a 'Siamese' time delay neural network. NeurIPS.",
        "[3] Hadsell, R., Chopra, S., & LeCun, Y. (2006). Dimensionality reduction by learning an invariant mapping. IEEE CVPR. (Contrastive Loss).",
        "[4] Schroff, F., Kalenichenko, D., & Philbin, J. (2015). FaceNet: A unified embedding for face recognition and clustering. IEEE CVPR. (Triplet Loss).",
        "[5] Hermans, A., Beyer, L., & Leibe, B. (2017). In defense of the triplet loss for person re-identification. arXiv:1703.07737. (Batch-Hard Mining).",
        "[6] He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. IEEE CVPR. (ResNet-18 / ResNet-34).",
        "[7] Dey, S., Dutta, A., Toledo, J. I., Ghosh, S. K., Lladós, J., & Pal, U. (2017). SigNet: Convolutional Siamese network for writer independent offline signature verification. arXiv:1707.02131.",
        "[8] Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. NeurIPS.",
        "[9] Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of Software Tools.",
    ]
    for ref in refs:
        doc.add_paragraph(ref)

    # 13. Code Attached
    add_heading(doc, "13. Attached Source Code", level=1)
    doc.add_paragraph("Core implementation modules of the Signature Forgery Detection system:")
    for title_c, rel_p in [
        ("13.1 Preprocessing Pipeline (src/preprocessing/preprocess_dataset.py)", "src/preprocessing/preprocess_dataset.py"),
        ("13.2 ResNet Siamese Architecture (src/models/siamese_resnet.py)", "src/models/siamese_resnet.py"),
        ("13.3 Contrastive Loss (src/models/contrastive_loss.py)", "src/models/contrastive_loss.py"),
        ("13.4 V3 Training Script (src/training/train_writer_aware_v3.py)", "src/training/train_writer_aware_v3.py"),
        ("13.5 V3 Reproducible Evaluator (src/verification/evaluate_v3.py)", "src/verification/evaluate_v3.py"),
        ("13.6 Streamlit Web Application (app/app.py)", "app/app.py"),
        ("13.7 Automated Test Suite (tests/test_pipeline.py)", "tests/test_pipeline.py"),
    ]:
        add_code_block(doc, title_c, ROOT / rel_p)

    # 14. Result Explained
    add_heading(doc, "14. Results Explained", level=1)
    doc.add_paragraph(
        "• Baseline Overfitting (V1/V2): Both V1 (94.14%) and V2 (93.36%) suffered from Epoch-1 overfitting on the "
        "33 training writers, resulting in high False Rejection Rates (23.86%–25.00%) when random impostors crowded "
        "near genuine embeddings.\n"
        "• Breakthrough With V3 (ResNet-18 + Augmentation + Batch-Hard): Transfer learning, signature-safe affine "
        "augmentations, and online Batch-Hard mining cut FRR by 6.3x (from 25.00% down to 3.98%), lifting Balanced "
        "Accuracy from 84.98% to 96.13% and ROC-AUC to 0.9927.\n"
        "• Peak Benchmark With V4 (ResNet-34 + 3-Angle TTA): Achieved 98.23% overall accuracy, 96.70% balanced "
        "accuracy, 0.9974 ROC-AUC, and only 1.48% FAR on the 2,200 unseen test queries. Under 3-zone confidence "
        "triage, V4 achieved 99.90% accuracy across 92.86% of automated decisions.\n"
        "• Real-World Deployment Finding: Testing real phone-camera photos in Streamlit revealed that EXIF orientation "
        "handling (ImageOps.exif_transpose) and matching V3's tighter genuine distribution (0.6777 threshold) are "
        "critical for reliable live demonstrations."
    )

    # 15. Knowledge Gained
    add_heading(doc, "15. Knowledge Gained From the Project", level=1)
    doc.add_paragraph(
        "1. Writer-Disjoint Evaluation Discipline: Learned why splitting by image leaks writer identity and inflates "
        "accuracy, whereas splitting strictly by writer_id measures true real-world generalization.\n"
        "2. Diagnosing & Fixing Overfitting: Observed how rising validation loss alongside falling training loss "
        "pinpoints memorization, and how pretrained backbones + data augmentation + hard negative mining solve it.\n"
        "3. Metric-Space Threshold Calibration: Understood the security trade-off between False Acceptance Rate (FAR) "
        "and False Rejection Rate (FRR), and how 3-zone triage achieves near-99.9% automated reliability.\n"
        "4. Train/Inference Parity: Learned that live web/webcam inputs must undergo identical OpenCV cropping, "
        "background cleaning, and EXIF upright correction as training images."
    )

    doc.save(DOCX_PATH)
    print("SAVED_DOCX:", DOCX_PATH)


if __name__ == "__main__":
    main()
