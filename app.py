import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import io
import base64
import torch
import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image

# Core imports from the new structure
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.core.model import PneumoniaModel
from src.core.data_loader import get_transforms

# Grad-CAM imports
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

app = FastAPI(title="Pneumonia Detection AI")

# Configuration
MODEL_PATH = "outputs/models/best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Global variables for model and transforms
model = None
cam = None
val_transform = None

@app.on_event("startup")
def load_model():
    global model, cam, val_transform
    print(f"Loading model on {DEVICE}...")
    
    # Initialize model
    model = PneumoniaModel(use_densenet=True, pretrained=False)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    
    # Initialize Grad-CAM
    target_layers = [model.backbone.features[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    
    # Get transforms
    _, val_transform = get_transforms(img_size=224)
    print("Model and Grad-CAM ready.")

# Serve static files for frontend
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")
    
    try:
        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image_cv2 = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        transformed = val_transform(image=image_rgb)
        input_tensor = transformed['image'].unsqueeze(0).to(DEVICE)
        
        # Inference
        with torch.no_grad():
            output = model(input_tensor)
            confidence = torch.sigmoid(output).item()
            prediction = "PNEUMONIA" if confidence >= 0.5 else "NORMAL"
        
        # Grad-CAM
        targets = [ClassifierOutputTarget(0)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]
        
        # Prepare original image for visualization (same as in evaluate.py)
        img_np = image_rgb.astype(np.float32) / 255.0
        img_np = cv2.resize(img_np, (224, 224))
        
        visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
        
        # Convert realization to base64
        res, vis_encoded = cv2.imencode(".png", cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
        vis_base64 = base64.b64encode(vis_encoded).decode("utf-8")
        
        return {
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "gradcam_image": f"data:image/png;base64,{vis_base64}"
        }
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
