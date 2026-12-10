# Signature Forgery Detection — Experiment Results Log

**Dataset:** CEDAR Offline Signatures (`2,640` images across `55` writers: `1,320` genuine, `1,320` forged)  
**Split Policy:** Strict writer-disjoint split (`33` train / `11` validation / `11` test writers) via `dataset/processed/splits/writer_split.csv`  
**Enrollment Protocol:** `8` genuine reference signatures per claimed writer, evaluated against `2,200` unseen test-writer queries (`176` genuine, `264` skilled forgeries, `1,760` cross-writer impostors) with validation-calibrated thresholds targeting `Impostor FAR ≤ 5%` and `Forgery FAR ≤ 5%`.

---

## 1. Benchmark Comparison (Unseen Test Writers)

| Metric | V1 (`writer_aware_siamese_model.pth`) | V2 (`writer_aware_siamese_model_v2.pth`) | V3 (`writer_aware_siamese_model_v3.pth`) | **V4 (`writer_aware_siamese_model_v4.pth`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Backbone** | Custom 4-Block CNN | Custom 4-Block CNN | Pretrained ResNet-18 (1-ch adapted) | **Pretrained ResNet-34 (1-ch adapted)** |
| **Loss / Mining** | Contrastive Loss (static pairs) | Contrastive Loss (static pairs) | Batch-Hard Triplet Loss (online mining) | **Batch-Hard Triplet Loss (online mining)** |
| **Augmentation / TTA** | None | None | Affine (±7°, scale 0.92–1.08) + ColorJitter | **Affine + ColorJitter + 3-Angle TTA (`0°, ±3°`)** |
| **Scoring** | Mean L2 Distance | Mean L2 Distance | Centroid L2 Distance | **Centroid L2 Distance (TTA)** |
| **Calibrated Threshold** | `0.235071` | `0.246759` | `0.677662` | `0.455659` |
| **Test Overall Accuracy** | 94.14% | 93.36% | 96.23% | **98.23%** |
| **Test Balanced Accuracy** | — | 84.98% | 96.13% | **96.70%** |
| **Test ROC-AUC** | — | 0.9616 | 0.9927 | **0.9974** |
| **Overall FAR** | — | 5.04% | 3.75% | **1.48%** |
| **Overall FRR** | 23.86% | 25.00% | **3.98%** | 5.11% |
| **Genuine Acceptance (176)** | 76.14% | 75.00% | **96.02%** | 94.89% |
| **Forged Rejection (264)** | **100.00%** | **100.00%** | 98.11% | 96.21% |
| **Impostor Rejection (1,760)** | 95.06% | 94.20% | 95.97% | **98.86%** |
| **3-Zone Auto-Decision Acc** | — | — | 98.01% (`93.77%` auto) | **99.90%** (`92.86%` auto) |

---

## 2. Experiment Details

### Experiment 1: V1 vs. V2 Baseline Audit
- **Files:** `src/training/train_writer_aware.py`, `src/verification/evaluate_enrollment.py`
- **Finding:** Both v1 and v2 overfit to the 33 training writers after **Epoch 1** (`pair_validation_loss` climbed from `0.067` to `0.193` by Epoch 13). As a result, v2's enrollment-level validation did not improve unseen-writer test accuracy (`93.36%` vs `94.14%`), and genuine FRR remained high (`25.00%`).
- **Artifacts:** `reports/writer_aware/test_enrollment_results.csv`, `reports/writer_aware/test_enrollment_results_v2.csv`

### Experiment 2: App Preprocessing Synchronization
- **Files:** `src/preprocessing/preprocess_dataset.py` (`preprocess_gray_array`), `app/app.py` (`extract_embedding`)
- **Change:** Extracted the OpenCV preprocessing pipeline (Gaussian blur, Otsu binarization, connected-component noise removal, tight bounding-box crop with 10% padding, square white-canvas centering, `224×224` resize) into a shared helper and wired it into `app/app.py` so live uploads and webcam captures match training distribution.

### Experiment 3: V3 Pretrained ResNet-18 + Augmentation + Batch-Hard Triplet Loss
- **Files:** `src/models/siamese_resnet.py`, `src/training/train_writer_aware_v3.py`
- **Validation Result (11 unseen validation writers, Epoch 2):**
  - Genuine Acceptance: **100.00%**
  - Impostor FAR: **3.69%**
  - Forgery FAR: **4.17%**
  - Balanced Accuracy: **98.12%**
- **Test Result (11 unseen test writers, `2,200` queries):**
  - Overall Accuracy: **96.23%** | Balanced Accuracy: **96.13%** | ROC-AUC: **0.9927**
  - Genuine Acceptance: **96.02%** (FRR cut from 25.00% → 3.98%)
  - Forged Rejection: **98.11%** | Impostor Rejection: **95.97%**
- **3-Zone Confidence Band Analysis (`T_low = 0.5760`, `T_high = 0.7793`):**
  - **93.77%** of queries handled automatically at **98.01% accuracy**
  - **6.23%** ambiguous queries routed to human review
- **Artifacts:** `models/writer_aware_siamese_model_v3.pth`, `reports/writer_aware/decision_threshold_v3.json`, `reports/writer_aware/test_enrollment_results_v3.csv`

### Experiment 4: V3 App Integration, Reproducible Evaluator & Automated Tests
- **Files:** `app/app.py`, `src/verification/evaluate_v3.py`, `tests/test_pipeline.py`
- **Changes:**
  - Wired `SiameseResNet`, `writer_aware_siamese_model_v3.pth`, `decision_threshold_v3.json`, Centroid L2 scoring, 3-zone triage (`AUTO-MATCH / HUMAN REVIEW / AUTO-REJECT`), and `app/enrollments_v3.db` into `app/app.py`.
  - Added standalone reproducible evaluator `src/verification/evaluate_v3.py` (Validation ROC-AUC `0.9993`, Test ROC-AUC `0.9927`).
  - Added `tests/test_pipeline.py` covering preprocessing, V3 checkpoint loading/L2 normalization, centroid distance, and SQLite enrollment (`4/4` tests passing in `0.269s`).

---

## 3. Next Steps Toward 99.99% Production Reliability
1. **Multi-Dataset Training (Data Scale — V4):** Add **BHSig260** / **GPDS** / **MCYT-75** writers to the training pool (from 33 writers → 200+ writers) while keeping CEDAR's 11 test writers as the held-out benchmark.
