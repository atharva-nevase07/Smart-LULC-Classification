# VIVA PREPARATION GUIDE – SMART LULC

**Official Project Title:** Land Use and Land Cover (LULC) Classification using Machine Learning Analytics  
**Application Name:** SMART LULC – AI-Powered Land Classification and Explainable Analysis System  
**Team:** Atharva Nevase, Shreya Naik, Snehal Pawar | **Guide:** Prof. Venkatesh Shinde

---

## 1. Core Concepts Summary

- **Project Introduction:** SMART LULC automatically classifies RGB satellite images into 10 land-cover categories using Deep Learning (Custom CNN and MobileNetV2) and explains predictions with Grad-CAM inside a Streamlit dashboard.
- **Problem Statement:** Manual interpretation of satellite imagery for urban planning, agriculture, and environmental monitoring is slow, expensive, and error-prone. Automated Deep Learning models can classify land cover rapidly, while Explainable AI builds trust in those predictions.
- **Objectives:** Dataset automation (EuroSAT RGB), reproducible 70/15/15 stratified splitting, training & comparing Custom CNN vs MobileNetV2, quantitative evaluation, Grad-CAM explainability, and an interactive web dashboard.
- **Why EuroSAT?** EuroSAT is a widely cited benchmark derived from Sentinel-2 satellite imagery containing 27,000 labeled 64×64 RGB patches across 10 balanced land-use/land-cover classes.
- **What is a CNN?** A Convolutional Neural Network uses learnable spatial filters (convolutions), nonlinear activations (ReLU), pooling, and fully connected layers to automatically extract edges, textures, and high-level patterns from images.
- **What is MobileNetV2?** A lightweight, high-efficiency CNN architecture using **depthwise separable convolutions** and **inverted residual blocks with linear bottlenecks**, ideal for 16 GB RAM laptops and CPU/edge deployment.
- **What is Transfer Learning?** Reusing weights pretrained on a large dataset (ImageNet, 1.2M images) as a feature extractor for a new task (EuroSAT), then fine-tuning the classification head and top layers.
- **What is Preprocessing?** Resizing images to the model's expected input dimensions (64×64 for Custom CNN, 224×224 for MobileNetV2), converting to RGB, normalizing pixel values with dataset mean/std, and applying training augmentations (flips, rotations, color jitter).
- **What is an Optimizer?** An algorithm (we use **AdamW**) that updates neural network weights using computed gradients to minimize the Cross-Entropy loss function.
- **What is a Confusion Matrix?** An N×N table comparing true labels (rows) against predicted labels (columns) to reveal which classes are classified accurately and which are confused with each other.
- **Accuracy vs Precision vs Recall vs F1-Score:**
  - **Accuracy:** Overall fraction of correct predictions.
  - **Precision:** Out of all images predicted as class X, how many truly belong to class X.
  - **Recall:** Out of all true class X images, how many did the model correctly find.
  - **F1-Score:** Harmonic mean of Precision and Recall.
- **What is Grad-CAM?** Gradient-weighted Class Activation Mapping computes gradients of the target class score with respect to the final convolutional feature maps, averages them to weight each channel, and produces a heatmap showing *where* the model looked.
- **Architecture:** Modular Python backend (`src/`), CLI scripts (`scripts/`), Streamlit multipage frontend (`app.py` + `pages/`), and `pytest` automated tests (`tests/`).
- **Advantages:** Fast CPU/GPU inference, transparent Grad-CAM explanations, reproducible splits, no API keys required.
- **Limitations:** Uses RGB patches only (no infrared/multispectral bands); performs single-image classification rather than multi-temporal change detection.
- **Future Scope:** Integrating georeferenced multi-temporal Sentinel-2 imagery from different dates to build a true Land Cover Change Detection pipeline.

---

## 2. 26 Likely Viva Questions & Answers

1. **What is Land Use and Land Cover (LULC) classification?**  
   *Answer:* Categorizing Earth's surface into physical cover types (Forest, River, SeaLake) and human land uses (Residential, Industrial, Highway, AnnualCrop) from satellite imagery.
2. **Why did you choose the EuroSAT dataset?**  
   *Answer:* It provides 27,000 real Sentinel-2 satellite patches across 10 standardized LULC classes, making it ideal for benchmarking CNNs.
3. **How did you split the dataset and prevent data leakage?**  
   *Answer:* Using a stratified 70% train, 15% validation, 15% test split with a fixed random seed (`42`) and verifying zero file-path overlap between splits.
4. **Why is stratification important in train/val/test splitting?**  
   *Answer:* It ensures every split has the same class proportions as the full dataset.
5. **What is the input size for your Custom CNN vs MobileNetV2?**  
   *Answer:* 64×64 RGB for Custom CNN (native EuroSAT resolution) and 224×224 RGB for MobileNetV2 (matching ImageNet pretraining).
6. **Why did you use Batch Normalization in Custom CNN?**  
   *Answer:* It stabilizes and accelerates training by normalizing layer activations across each mini-batch.
7. **What is the role of Dropout?**  
   *Answer:* Dropout randomly zeroes a fraction of activations during training to reduce overfitting.
8. **Why use `CrossEntropyLoss`?**  
   *Answer:* It combines `LogSoftmax` and `NLLLoss`, which is the standard loss for multi-class classification.
9. **What is the difference between Softmax confidence and true probability?**  
   *Answer:* Softmax outputs normalized scores summing to 1 across the 10 known classes; it reflects model confidence, not a calibrated guarantee of correctness.
10. **Why did you choose MobileNetV2 over heavier models like VGG16 or ResNet152?**  
    *Answer:* MobileNetV2 uses depthwise separable convolutions and inverted residuals, achieving strong accuracy with far fewer parameters and faster CPU execution.
11. **What happens when you freeze the MobileNetV2 backbone?**  
    *Answer:* Pretrained feature-extractor weights are locked (`requires_grad=False`) so only the new 10-class classifier head is trained initially, preventing catastrophic forgetting.
12. **Why fine-tune the top backbone layers after head training?**  
    *Answer:* Unfreezing the top convolutional blocks with a smaller learning rate (`1e-4`) lets high-level features adapt specifically to overhead satellite textures.
13. **What is Early Stopping?**  
    *Answer:* Stopping training automatically if validation accuracy stops improving for a set number of epochs (`patience=4`), preventing overfitting and saving time.
14. **What does `ReduceLROnPlateau` do?**  
    *Answer:* It reduces the learning rate by half when validation accuracy plateaus, helping the optimizer settle into a better minimum.
15. **Why did you use data augmentation only on the training set?**  
    *Answer:* Augmentations (flips, rotations, color jitter) improve generalization, whereas validation and test sets must remain unaltered for fair evaluation.
16. **How does your system handle CPU vs GPU execution?**  
    *Answer:* `get_device()` checks `torch.cuda.is_available()` and automatically selects CUDA if available or falls back to CPU.
17. **How does Grad-CAM work mathematically?**  
    *Answer:* It computes the gradient of the predicted class logit with respect to the last convolutional layer's feature maps, global-average-pools those gradients as channel weights, sums the weighted feature maps, and applies ReLU.
18. **Why apply ReLU in Grad-CAM?**  
    *Answer:* We only want to visualize features that have a *positive* influence on increasing the target class score.
19. **Which layer of MobileNetV2 is used for Grad-CAM?**  
    *Answer:* The final convolutional feature block (`model.features[-1]`), which preserves spatial layout while capturing high-level semantic concepts.
20. **What do red vs blue regions mean in the Grad-CAM overlay?**  
    *Answer:* Red/yellow regions contributed most strongly to the predicted class; blue regions had little influence.
21. **Why is `num_workers=0` used in PyTorch DataLoaders on Windows?**  
    *Answer:* Windows uses `spawn` instead of `fork` for multiprocessing; `num_workers=0` avoids high memory overhead and spawn errors on 16 GB RAM laptops.
22. **How do you handle corrupted or invalid user uploads?**  
    *Answer:* `load_and_validate_image()` checks for empty bytes, unsupported extensions, and unreadable image streams, raising clean errors shown in the UI.
23. **How do you prevent reloading the model on every prediction?**  
    *Answer:* Trained models are cached in memory (`_MODEL_CACHE`) keyed by model name and checkpoint modification time.
24. **Does this project perform real-time satellite change detection?**  
    *Answer:* No—it performs single-image LULC classification. True change detection requires georeferenced multi-temporal imagery from the same coordinates on different dates.
25. **What is the difference between macro-averaged and weighted-averaged F1?**  
    *Answer:* Macro F1 averages class F1 scores equally; weighted F1 weights each class by its support (number of samples).
26. **How did you test the software quality of this project?**  
    *Answer:* We wrote automated `pytest` unit tests covering dataset splits, model forward passes, inference error handling (missing/corrupt checkpoints), and Grad-CAM output validation.
