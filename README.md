# PneumoAI: Clinical-Grade Pneumonia Detection

PneumoAI is an end-to-end deep learning solution for detecting pneumonia in chest X-ray images. It combines a high-performance **DenseNet121** backbone with a **FastAPI** backend and a modern **Glassmorphism** web interface to provide a professional, interpretable diagnostic assistance tool.

---

## 📸 Presentation
- **Diagnostic Engine**: DenseNet121 (Convolutional Neural Network)
- **Interpretability**: Grad-CAM (Gradient-weighted Class Activation Mapping)
- **Full-Stack**: FastAPI + Vanilla HTML5/CSS3/JS
- **Theme**: Premium Dark Mode with Glassmorphism accents

---

## 🧠 Technical Architecture

### 1. The Model: Why DenseNet121?
For medical imaging, architectural choices are critical. We chose **DenseNet121** (Densely Connected Convolutional Networks) because:
- **Feature Reuse**: Each layer receives inputs from all preceding layers, making it highly efficient for detecting subtle textures like fluid or inflammation in lungs.
- **Vanishing Gradient Mitigation**: The dense connections ensure a strong gradient flow during training.
- **Pre-trained Weights**: We leverage ImageNet pre-training for transfer learning, allowing the model to understand edges and shapes before fine-tuning on X-ray unique morphology.

### 2. Interpretability with Grad-CAM
In clinical settings, a "black box" prediction isn't enough. Our engine uses **Grad-CAM** to produce heatmaps. 
- It looks at the gradients of the final convolutional layer to identify which specific regions of the lung influenced the model's decision.
- **Clinical Value**: Allows radiologists to verify if the AI is looking at actual lung opacities or irrelevant background noise (e.g., medical tubes or bone structures).

---

## 📂 Project Structure

A professional, decoupled directory structure ensures maintainability:

```text
pneumonia_detection/
├── data/               # Strict 70/15/15 split (Zero Leakage)
├── src/                # Core Package
│   ├── core/           # Architecture & Data Loading logic
│   ├── training/       # Training loops & Schedulers
│   └── evaluation/     # Metric calculation & Grad-CAM generation
├── outputs/            # Training Artifacts
│   ├── models/         # Trained weight files (.pth)
│   ├── plots/          # Performance graphs (Loss, Acc, ROC, CM)
│   └── gradcam/        # Exported interpretability heatmaps
├── static/             # Web Assets (Premium Frontend)
├── app.py              # FastAPI Application (Entry point)
├── requirements.txt    # Managed dependencies
└── README.md           # You are here
```

---

## 🧼 The Data Strategy: De-Leaking

Standard X-ray datasets often contain multiple images per patient. If these are split randomly, the model might "memorize" a patient in training and recognize them in testing, leading to **Data Leakage** and artificially high metrics.

**Our Solution**:
- **Base-Name Grouping**: We reorganize the dataset by grouping augmented images and original files by their unique patient ID.
- **Strict Split**: We maintain a strict **70% Train / 15% Val / 15% Test** ratio where a patient in one split NEVER appears in another.
- **Normalization**: Images are normalized using ImageNet statistics (`mean=[0.485, 0.456, 0.406]`) to match the pre-training distribution.

---

## 🚀 Getting Started

### 1. Environment Setup
```bash
# Clone the repository and install dependencies
pip install -r requirements.txt
```

### 2. Launching the Web App
```bash
python app.py
```
Open your browser at `http://localhost:8000`. 
- **Upload**: Drag-and-drop any X-ray image.
- **Analyze**: Visualize real-time confidence scores and Grad-CAM focus areas.

### 3. Training & Evaluation
Customize training parameters in `src/training/train.py` and run:
```bash
# To train
python src/training/train.py

# To evaluate existing weights
python src/evaluation/evaluate.py
```

---

## 🛠️ Tech Stack Constants
- **Backend**: `FastAPI` (Asynchronous Python Framework)
- **DL Framework**: `PyTorch` 
- **Augmentations**: `Albumentations` (Medical-safe rotations and brightness shifts)
- **Visualization**: `Matplotlib`, `OpenCV`, `Grad-CAM`
- **Frontend**: Glassmorphism CSS (Blur-behind, transparency, variable-blur gradients)

---

## ⚠️ Clinical Disclaimer
This project is intended for research and educational purposes only. It is **not** a cleared medical device. The AI predictions are designed to assist, not replace, the judgment of a qualified medical professional.

---
*Created with focus on clinical precision and technical excellence.*
