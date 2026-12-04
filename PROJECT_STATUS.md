# PROJECT STATUS – SMART LULC

**Official Project Title:** Land Use and Land Cover (LULC) Classification using Machine Learning Analytics  
**Application Name:** SMART LULC – AI-Powered Land Classification and Explainable Analysis System  
**Last Updated:** 2026-12-04  

---

## 1. Environment & Hardware Status
- **Operating System:** Windows 11 (64-bit)
- **Python Version:** 3.14.3
- **PyTorch / Torchvision:** `2.14.0+cpu` / `0.29.0+cpu`
- **Hardware Mode:** CPU (12 cores, 15.69 GB RAM; CUDA not available)
- **Dependencies:** All required packages verified via `scripts/check_environment.py`.

---

## 2. Dataset Status
- **Dataset:** EuroSAT RGB (`data/raw/EuroSAT_RGB`)
- **Total Images:** 27,000 across all 10 official classes
- **Stratified Split (seed 42, zero overlap):**
  - Training: 18,900 images (70%)
  - Validation: 4,050 images (15%)
  - Testing: 4,050 images (15%)

---

## 3. Model Training & Evaluation Results (Actual Test Set: 4,050 Images)

| Model | Training Mode | Checkpoint | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Custom CNN** | Full dataset (from scratch) | `models/cnn/best_cnn.pth` (epoch 3, val acc 77.21%) | **57.31%** | **69.89%** | **57.31%** | **58.19%** |
| **MobileNetV2** | Transfer Learning (ImageNet head + top-4 block fine-tune) | `models/mobilenetv2/best_mobilenetv2.pth` (fine-tune epoch 3, val acc 93.41%) | **94.32%** | **94.33%** | **94.32%** | **94.31%** |

### Generated Evidence & Artifacts
- `results/metrics/metrics.json`
- `results/metrics/classification_report.json`
- `results/graphs/confusion_matrix_cnn.png`
- `results/graphs/confusion_matrix_mobilenetv2.png`
- `results/graphs/training_history.png`
- `results/graphs/model_comparison.png`
- `results/predictions/sample_gradcam_evidence.png`

---

## 4. Implemented & Tested Features
- [x] EuroSAT RGB automated downloader, validator, and stratified splitter (`src/dataset.py`)
- [x] Deterministic preprocessing & training augmentation (`src/preprocessing.py`)
- [x] Custom CNN & MobileNetV2 Transfer Learning (`src/models.py`, `src/train.py`)
- [x] Unseen test-set evaluation & chart generation (`src/evaluate.py`)
- [x] Inference module with missing/corrupt checkpoint and invalid-image handling (`src/inference.py`)
- [x] MobileNetV2 Grad-CAM heatmap & overlay explainability (`src/gradcam.py`)
- [x] 6-page dark-navy Streamlit dashboard (`app.py`, `pages/1_Classification.py` – `pages/5_About_Project.py`)
- [x] Automated `pytest` suite (`tests/`): **10/10 tests passed**
- [x] Streamlit headless startup verified (HTTP 200)

---

## 5. Exact Commands to Execute
```powershell
# 1. Verify environment
python scripts/check_environment.py

# 2. Run automated tests
pytest tests -v

# 3. Launch Streamlit dashboard
streamlit run app.py
```
(Or double-click `run_app.bat` on Windows.)

---

## 6. Remaining Notes / Known Limitations
- Execution ran on CPU (`CUDA Available: False`), so training used native `64×64` EuroSAT resolution for practical CPU runtime.
- Custom CNN achieved 57.31% test accuracy in this 6-epoch CPU run, whereas MobileNetV2 with ImageNet transfer learning achieved **94.32%** test accuracy.
- The system performs single-image LULC classification; multi-temporal land-cover change detection is documented as Future Scope.
