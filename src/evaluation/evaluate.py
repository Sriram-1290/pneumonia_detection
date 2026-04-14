import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
import sys
from pathlib import Path

# Add project root to sys.path for absolute imports
root_path = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(root_path))

from src.core.data_loader import get_dataloaders
from src.core.model import PneumoniaModel

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

def evaluate_model(data_dir, model_path="outputs/models/best_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    _, _, test_loader = get_dataloaders(data_dir, batch_size=32, num_workers=4)

    model = PneumoniaModel(use_densenet=True, pretrained=False)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model weights from {model_path}")
    else:
        print(f"Warning: {model_path} not found. Evaluating with random weights.")
    
    model.to(device)
    model.eval()

    all_preds_probs = []
    all_preds = []
    all_labels = []

    print("Evaluating on test set...")
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs).squeeze().cpu().numpy()
            
            # Catch single item batches that lose dimension
            if probs.ndim == 0:
                probs = np.expand_dims(probs, axis=0)
                
            preds = (probs >= 0.5).astype(int)
            
            all_preds_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_preds_probs = np.array(all_preds_probs)

    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    try:
        auc = roc_auc_score(all_labels, all_preds_probs)
    except ValueError:
        auc = 0.0 # Handles edge case if test set has only 1 class

    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test Precision: {prec:.4f}")
    print(f"Test Recall: {rec:.4f}")
    print(f"Test F1-Score: {f1:.4f}")
    print(f"Test ROC-AUC: {auc:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Normal', 'Pneumonia'])
    plt.yticks(tick_marks, ['Normal', 'Pneumonia'])
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    
    # Add text to CM
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    os.makedirs("outputs/plots", exist_ok=True)
    plt.savefig('outputs/plots/results_confusion_matrix.png')
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(all_labels, all_preds_probs)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    os.makedirs("outputs/plots", exist_ok=True)
    plt.savefig('outputs/plots/results_roc_curve.png')
    plt.close()

    print("Evaluation plots saved.")

def generate_gradcam(data_dir, model_path="outputs/models/best_model.pth", num_images=5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = PneumoniaModel(use_densenet=True, pretrained=False)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    target_layers = [model.backbone.features[-1]] # Last conv layer of DenseNet121

    cam = GradCAM(model=model, target_layers=target_layers)

    _, _, test_loader = get_dataloaders(data_dir, batch_size=1, num_workers=0)
    
    # Create directory for Grad-CAM images
    os.makedirs('outputs/gradcam', exist_ok=True)

    images_processed = 0
    
    # ImageNet stats to un-normalize
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    for i, (image, label) in enumerate(test_loader):
        if images_processed >= num_images:
            break
            
        input_tensor = image.to(device)
        
        # Pneumonia is class 1.
        # BCE loss model output is a single logit. Grad-CAM handles this internally, 
        # but for Binary classification, we target the single output feature (0).
        targets = [ClassifierOutputTarget(0)]

        # Generate CAM
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        
        # In this batch, grayscale_cam has shape (1, 224, 224)
        grayscale_cam = grayscale_cam[0, :]

        # Prepare image for visualization
        img_np = image.squeeze().cpu().numpy().transpose(1, 2, 0)
        # Un-normalize
        img_np = std * img_np + mean
        img_np = np.clip(img_np, 0, 1)

        visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

        gt_label = "Pneumonia" if label.item() == 1.0 else "Normal"
        
        # Real prediction
        with torch.no_grad():
            output = model(input_tensor)
            pred_prob = torch.sigmoid(output).item()
            pred_label = "Pneumonia" if pred_prob >= 0.5 else "Normal"

        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(img_np)
        plt.title(f"Original - GT: {gt_label}")
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.imshow(visualization)
        plt.title(f"Grad-CAM - Pred: {pred_label} ({pred_prob:.2f})")
        plt.axis('off')

        plt.savefig(f'outputs/gradcam/cam_img_{i}.png')
        plt.close()
        
        images_processed += 1

    print(f"Generated {images_processed} Grad-CAM visualizations in 'outputs/gradcam/'")

if __name__ == '__main__':
    data_dir = r"d:\projects\pneumonia_detection\data"
    evaluate_model(data_dir)
    generate_gradcam(data_dir, num_images=5)
