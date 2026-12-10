<div align="center">

# ✍️ Writer-Aware Signature Forgery Detection

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Metric%20Learning-ee4c2c)
![OpenCV](https://img.shields.io/badge/OpenCV-Preprocessing-5C3EE8)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B)
![Best Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.23%25-brightgreen)
![ROC-AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.9974-brightgreen)

An end-to-end **Deep Metric Learning** system that detects **skilled forgeries** and **impostor signatures** from static signature images.  
Instead of training a fixed classifier that breaks whenever a new person joins, a user **enrolls once with 8 genuine signatures**.  
The model compares any future signature against their personal 256-D embedding baseline in milliseconds—tested strictly on **unseen writers**.

<br/>

<img src="reports/final_report/figures/accuracy_comparison.png" width="88%" alt="Model Accuracy Progression" />

</div>

---

## 🔍 What Problem Does This Solve?

Traditional signature classifiers fail when new users are added because they require retraining the entire model. This project solves that limitation using a **Siamese Metric Learning** network, allowing any new user to enroll in seconds using 8 genuine samples with zero retraining.

Skilled forgeries often look visually close to genuine signatures, so **Online Batch-Hard Triplet Loss** is used to explicitly push close forgeries and random impostors away from genuine embeddings. For real-world phone and webcam photos, a shared **OpenCV preprocessing pipeline** corrects EXIF orientation, removes background noise with Otsu thresholding, crops tightly with 10% padding, and centers every signature on a clean `224×224` white canvas. Decision thresholds are calibrated under `FAR ≤ 5%` with optional **3-Zone Triage** (`Auto-Accept` / `Human Review` / `Auto-Reject`) to balance security and convenience.

---

## 📊 Actual Model Results (11 Unseen CEDAR Test Writers — 2,200 Queries)

All evaluations were conducted on **11 completely unseen test writers** (`176` genuine, `264` skilled forgeries, and `1,760` cross-writer impostor queries) using **8 enrolled genuine references** per writer:

* **V1 — Custom 4-Block CNN + Contrastive Loss**  
  Achieved **94.14%** overall accuracy, rejecting **100.00%** of skilled forgeries and **95.06%** of impostors, while accepting **76.14%** of genuine signatures (`23.86%` FRR).

* **V2 — Custom 4-Block CNN + Enrollment Validation**  
  Achieved **93.36%** overall accuracy, **84.98%** balanced accuracy, and **0.9616** ROC-AUC, with **100.00%** forgery rejection, **94.20%** impostor rejection, and **75.00%** genuine acceptance (`25.00%` FRR).

* **V3 — ResNet-18 + Augmentation + Batch-Hard Triplet**  
  Achieved **96.23%** overall accuracy, **96.13%** balanced accuracy, and **0.9927** ROC-AUC. Genuine acceptance jumped to **96.02%** (cutting FRR **6.3×** down to **3.98%**), alongside **98.11%** forgery rejection and **95.97%** impostor rejection (`98.01%` 3-zone auto-decision accuracy across `93.77%` of queries).

* **V4 — ResNet-34 + Augmentation + Batch-Hard + 3-Angle TTA**  
  Achieved the highest overall accuracy at **98.23%**, **96.70%** balanced accuracy, and **0.9974** ROC-AUC, with **94.89%** genuine acceptance (`5.11%` FRR), **96.21%** forgery rejection, and **98.86%** impostor rejection (`1.48%` overall FAR). Using a 3-zone review band (`[0.3873, 0.5240]`), **92.86%** of signatures are handled automatically at **99.90%** accuracy, routing only **7.14%** borderline cases to human review.

---

## 📈 Graphs & Visual Analysis

### 1. Model Accuracy Progression (V1 → V4)

<div align="center">
  <img src="reports/final_report/figures/accuracy_comparison.png" width="85%" alt="Model Accuracy Comparison" />
</div>

V1 and V2 rejected forgeries well (`100%`) but rejected `24–25%` of genuine signatures. V3 and V4 solved that bottleneck—lifting Genuine Acceptance to **96.02% (V3)** and Overall Accuracy to **98.23% (V4)**.

---

### 2. Confusion Matrices on Unseen Test Writers (V3 vs. V4)

<div align="center">
  <img src="reports/final_report/figures/confusion_matrices.png" width="88%" alt="V3 and V4 Confusion Matrices" />
</div>

On the 2,200 unseen test queries, **V3 (`ResNet-18`)** recorded `1,948` True Negatives, `76` False Positives (`3.75%` FAR), `7` False Negatives (`3.98%` FRR), and `169` True Positives. **V4 (`ResNet-34 + TTA`)** further reduced False Positives to `30` (`1.48%` FAR), with `1,994` True Negatives, `9` False Negatives (`5.11%` FRR), and `167` True Positives.

---

### 3. Training vs. Validation Loss (Why V1/V2 Overfitted)

<div align="center">
  <img src="reports/final_report/figures/training_vs_validation.png" width="80%" alt="Training vs Validation Loss" />
</div>

When training a custom CNN from scratch on only 33 writers without augmentation, training loss dropped smoothly (`0.0999 → 0.0097`), but validation loss climbed monotonically after **Epoch 1** (`0.0673 → 0.1927`). This proved the model was memorizing training writers and led directly to V3/V4's transfer learning and augmentation design.

---

### 4. Validation Error Rate vs. Validation Loss

<div align="center">
  <img src="reports/final_report/figures/error_vs_loss.png" width="80%" alt="Error vs Loss" />
</div>

As validation Contrastive Loss rises across epochs, enrollment balanced error rises directly with it (from `10.36%` at Epoch 1 to `28.24%` by Epoch 13), confirming that validation loss reliably predicts unseen-writer error.

---

### 5. Preprocessing & Diagnostic Curves (Baseline Analysis)

<div align="center">
  <img src="reports/graphs/preprocessing_comparison.png" width="85%" alt="Preprocessing Comparison" />
</div>

Raw CEDAR scans vary in size and whitespace. `preprocess_gray_array()` removes background noise via Otsu thresholding, crops tightly around the signature with 10% padding, centers it on a square white canvas, and resizes to `224×224`.

<div align="center">
  <img src="reports/graphs/roc_curve.png" width="48%" alt="ROC Curve" />
  <img src="reports/graphs/far_frr_curve.png" width="48%" alt="FAR FRR Curve" />
</div>

The ROC curve (left) illustrates threshold-independent separability on the baseline pair audit, while the FAR/FRR curve (right) shows the trade-off between security (False Acceptance Rate) and convenience (False Rejection Rate) across decision thresholds.

---

## 🧪 Hyperparameter Ablation Results

To understand how training parameters affect validation performance, controlled runs were executed on GPU (`reports/final_report/parameter_ablation.csv`):

* **Learning Rate Variation (`1e-3`, `1e-4`, `1e-5`):**  
  On the custom CNN, `1e-5` achieved the best validation ROC-AUC (`0.9543`) and accuracy (`86.25%`), compared to `0.9257` AUC (`81.88%`) at `1e-4` and `0.7227` AUC (`70.00%`) at `1e-3`, showing that high learning rates destabilize metric embeddings. For pretrained ResNet backbones in V3/V4, differential learning rates (`1e-4` backbone, `5e-4` head) gave the best convergence.

* **Image Size Variation (`112×112`, `160×160`, `224×224`):**  
  Controlled 4-epoch runs achieved `0.9548` AUC (`86.25%`) at `112×112`, `0.9207` AUC (`81.88%`) at `160×160`, and `0.9263` AUC (`81.88%`) at `224×224`, while `224×224` was retained for ResNet-18/34 to preserve fine stroke detail and pretrained filter alignment.

* **Batch Size Variation (`8`, `16`, `32`):**  
  Smaller pair batches (`8`) reached `0.9678` AUC (`88.12%`) compared to `0.9258` (`81.25%`) at `16` and `0.9524` (`86.88%`) at `32`. In V3/V4, writer-balanced batches (`11` writers × `16` images = `176` images) enabled effective online Batch-Hard Triplet mining.

* **Number of Epochs Variation (`1`, `2`, `4`, `8`):**  
  In the small-subset ablation, validation performance peaked at `8` epochs (`0.9615` AUC, `91.88%` accuracy, `0.1200` loss), whereas on the full 33-writer dataset, early stopping selected `Epoch 1–2` as optimal before writer memorization began.

---

## 🏗️ How the System Works

```mermaid
flowchart LR
    A["Input Signature<br/>(Upload / Webcam)"] --> B["EXIF Upright + Grayscale<br/>+ Otsu Noise Removal"]
    B --> C["Tight Crop (10% Pad)<br/>+ Square Canvas (224x224)"]
    C --> D["Siamese ResNet Backbone<br/>(L2-Normalized 256-D)"]
    D --> E{"Mode?"}
    E -- "Register (8 samples)" --> F["Store Embeddings<br/>in SQLite"]
    E -- "Verify (1 sample)" --> G["Centroid L2 Distance<br/>vs. Enrolled Refs"]
    G --> H{"Distance < Threshold?"}
    H -- "Yes" --> I["GENUINE SIGNATURE"]
    H -- "No" --> J["FORGED / DIFFERENT"]
```

---

## 📁 Project Structure

```text
Signature_Forgery_Detection/
├── app/
│   └── app.py                          # Streamlit web app (Registration + Verification)
├── models/                             # Saved checkpoints (.pth ignored in Git)
├── reports/
│   ├── experiments/experiment_results.md
│   ├── final_report/
│   │   ├── figures/                    # Accuracy, confusion matrix, loss & error charts
│   │   ├── generate_report_assets.py   # Generates figures & parameter_ablation.csv
│   │   ├── build_word_report.py        # Builds the 15-section Word (.docx) report
│   │   └── Signature_Forgery_Detection_Project_Report.docx
│   ├── graphs/ & tables/               # EDA, ROC/EER, and per-writer diagnostics
│   └── writer_aware/                   # Calibrated thresholds (.json) & test CSVs
├── src/
│   ├── data/                           # Dataset inspection & numerical EDA
│   ├── models/                         # SiameseCNN, SiameseResNet, ContrastiveLoss
│   ├── preprocessing/                  # Shared OpenCV preprocessing pipeline
│   ├── training/                       # V1–V4 writer-aware training scripts
│   └── verification/                   # Enrollment evaluation scripts
├── tests/
│   └── test_pipeline.py                # Automated unit tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Setup Environment
```powershell
git clone <your-repo-url>
cd Signature_Forgery_Detection
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Prepare CEDAR Dataset
Download the CEDAR offline signature dataset into `dataset/raw/CEDAR/signatures/` (`full_org/` and `full_forg/`), then run:
```powershell
python src/preprocessing/preprocess_dataset.py
python src/training/split_dataset.py
```

### 3. Train, Evaluate & Test
```powershell
# Train V3 (ResNet-18 + Batch-Hard Triplet)
python src/training/train_writer_aware_v3.py

# Evaluate V3 on unseen validation & test writers
python src/verification/evaluate_v3.py

# Run automated unit tests
python -m unittest discover -s tests -v
```

### 4. Launch the Web App
```powershell
python -m streamlit run app/app.py
```
1. **Step 1 — Registration:** Enter a name and upload or capture via webcam **8 genuine signatures**.
2. **Step 2 — Verification:** Upload or capture **1 signature** to view the **Centroid Distance**, **Decision Threshold**, and **Genuine vs. Forged / Different** result.

---

## 📚 Full Report & References

* **Complete 15-Section Word Report:** [Signature_Forgery_Detection_Project_Report.docx](reports/final_report/Signature_Forgery_Detection_Project_Report.docx)
* **Detailed Experiment Log:** [experiment_results.md](reports/experiments/experiment_results.md)
* **Citations:** Kalera et al. (2004, CEDAR), Bromley et al. (1993, Siamese Networks), Hadsell et al. (2006, Contrastive Loss), Hermans et al. (2017, Batch-Hard Triplet Loss), He et al. (2016, ResNet), Dey et al. (2017, SigNet).
