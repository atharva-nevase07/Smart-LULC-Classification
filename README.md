# SMART LULC – AI-Powered Land Classification and Explainable Analysis System

**Official Project Title:** Land Use and Land Cover (LULC) Classification using Machine Learning Analytics  
**Team Members:** Atharva Nevase, Shreya Naik, Snehal Pawar  
**Project Guide:** Prof. Venkatesh Shinde  

---

## 1. Project Overview
SMART LULC is an end-to-end Deep Learning and Explainable AI (XAI) application that automatically classifies RGB satellite imagery into **10 official EuroSAT land-cover categories**:
1. `AnnualCrop`
2. `Forest`
3. `HerbaceousVegetation`
4. `Highway`
5. `Industrial`
6. `Pasture`
7. `PermanentCrop`
8. `Residential`
9. `River`
10. `SeaLake`

It compares a **Custom Convolutional Neural Network (CNN)** trained from scratch against **MobileNetV2 (Transfer Learning)** and uses **Grad-CAM** to visually highlight which regions of a satellite image influenced MobileNetV2's prediction.

---

## 2. Main Objectives
- Automate downloading, validation, and stratified splitting (70% Train / 15% Val / 15% Test) of the EuroSAT RGB dataset.
- Train and evaluate both Custom CNN and MobileNetV2 models on identical data splits without data leakage.
- Compute real test-set metrics (Accuracy, Precision, Recall, F1-score, Confusion Matrix, and per-class reports).
- Provide an interactive Streamlit dashboard for image upload, prediction, confidence visualization, and Grad-CAM explainability.

---

## 3. Technologies Used
- **Language:** Python 3.11+ (tested on Python 3.14)
- **Deep Learning:** PyTorch, Torchvision
- **Dataset:** EuroSAT RGB (27,000 images across 10 classes)
- **Evaluation & Visualization:** Scikit-learn, Matplotlib, Plotly
- **Explainable AI:** Grad-CAM
- **Frontend:** Streamlit

---

## 4. Folder Structure
```text
Smart_LULC_Project/
├── app.py                      # Main Streamlit Dashboard (Page 1)
├── requirements.txt            # Python dependencies
├── setup.bat                   # Windows dependency installer
├── download_dataset.bat        # Windows dataset downloader
├── train_models.bat            # Windows training & evaluation runner
├── run_app.bat                 # Windows Streamlit launcher
├── README.md
├── PROJECT_STATUS.md
├── VIVA_PREPARATION.md
├── src/
│   ├── config.py               # Central paths, classes, and hyperparameters
│   ├── dataset.py              # EuroSAT downloader, validator, stratified splits, DataLoaders
│   ├── preprocessing.py        # Transforms, augmentations, and image validation
│   ├── models.py               # CustomCNN and MobileNetV2 architectures
│   ├── train.py                # Training loops, early stopping, and checkpoints
│   ├── evaluate.py             # Test-set evaluation and chart generation
│   ├── inference.py            # Model loading, caching, and prediction
│   ├── gradcam.py              # MobileNetV2 Grad-CAM heatmap & overlay generator
│   ├── ui.py                   # Dark-navy Streamlit theme and card components
│   └── utils.py                # Device detection (CUDA/CPU), seeding, JSON helpers
├── pages/
│   ├── 1_Classification.py     # Image upload & prediction page
│   ├── 2_Model_Performance.py  # Metrics, comparison charts, confusion matrices
│   ├── 3_Explainable_AI.py     # Grad-CAM visualization page
│   ├── 4_Dataset_Explorer.py   # Class distribution, sample images, preprocessing info
│   └── 5_About_Project.py      # Academic overview, team, limitations, future scope
├── scripts/
│   ├── check_environment.py    # Python, RAM, GPU/CUDA, and package check
│   ├── download_dataset.py     # CLI dataset download & split generator
│   ├── train_cnn.py            # CLI Custom CNN trainer
│   ├── train_mobilenet.py      # CLI MobileNetV2 trainer
│   └── evaluate_models.py      # CLI evaluation & chart generator
├── models/                     # Saved model checkpoints (.pt)
├── data/                       # Raw and processed dataset splits
├── results/                    # Saved metrics (.json) and graphs (.png)
└── tests/                      # Automated pytest suite
```

---

## 5. Beginner-Friendly Setup & Usage (Windows)

### Step 1: Install Dependencies
Double-click **`setup.bat`** or run in terminal:
```powershell
pip install -r requirements.txt
python scripts/check_environment.py
```

### Step 2: Download & Prepare EuroSAT Dataset
Double-click **`download_dataset.bat`** or run:
```powershell
python scripts/download_dataset.py
```
This downloads `EuroSAT_RGB.zip` (resumable if interrupted), extracts it to `data/raw/`, validates all 10 classes, and creates a reproducible 70/15/15 stratified split in `data/processed/splits.csv`.

### Step 3: Train & Evaluate Models
Double-click **`train_models.bat`** or run:
```powershell
python scripts/train_cnn.py
python scripts/train_mobilenet.py
python scripts/evaluate_models.py
```
**Fast Smoke-Test Mode** (for quick verification on CPU):
```powershell
python scripts/train_cnn.py --epochs 2 --smoke-test
python scripts/train_mobilenet.py --head-epochs 2 --finetune-epochs 1 --smoke-test
python scripts/evaluate_models.py --smoke-test
```

### Step 4: Launch the Streamlit Dashboard
Double-click **`run_app.bat`** or run:
```powershell
streamlit run app.py
```

---

## 6. How to Upload Images & Use Grad-CAM
1. Open **Image Classification** in the left sidebar.
2. Upload a `.jpg`, `.jpeg`, or `.png` satellite image (or select a sample from the local EuroSAT dataset).
3. Choose **MobileNetV2** or **Custom CNN** and click **Predict Land Cover** to view the predicted class, softmax confidence score, and Top-3 predictions.
4. Open **Explainable AI** in the sidebar to generate the **Grad-CAM Heatmap** and **Overlay** for MobileNetV2. Red/yellow regions indicate the areas that contributed most to the prediction.

---

## 7. Troubleshooting
- **Missing Model Error:** Train the model first using `train_cnn.py` or `train_mobilenet.py`.
- **Pretrained Weights Offline Error:** If ImageNet weights cannot be downloaded, MobileNetV2 falls back to random initialization and prints a warning.
- **Low RAM / Slow CPU Training:** Keep `DEFAULT_NUM_WORKERS = 0` in `src/config.py` and use `--batch-size 16` or `--smoke-test` when testing on CPU.
