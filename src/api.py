import os
import io
import base64
import torch
from torch import nn
from torchvision import transforms, models
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from PIL import Image

app = FastAPI(title="AgroVision-UAV")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "models/plantvillage_resnet18.pth"

model = None
class_names = []

if os.path.exists(model_path):
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint["class_names"]
    
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def explain_prediction(label: str) -> str:
    explanations = {
        "Tomato_healthy": "No visible disease symptoms detected.",
        "Potato___Early_blight": "Potential early blight symptoms detected.",
        "Potato___Late_blight": "Potential late blight symptoms detected.",
        "Pepper__bell___healthy": "Leaf appears healthy.",
        "Pepper__bell___Bacterial_spot": "Possible bacterial spot symptoms detected.",
    }
    return explanations.get(label, "Model produced a classification result for this crop image.")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": None,
            "confidence": None,
            "image_data": None,
            "explanation": None,
            "error": None,
        },
    )

@app.post("/predict-page", response_class=HTMLResponse)
async def predict_page(request: Request, file: UploadFile = File(...)):
    if model is None:
        return templates.TemplateResponse(
            "index.html", 
            {
                "request": request,
                "prediction": None,
                "confidence": None,
                "image_data": None,
                "explanation": None,
                "error": f"Model not found at {model_path}. Train it first.",
            },
        )
        
    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        image_for_model = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(image_for_model)
            probs = torch.softmax(outputs, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_idx].item()
            
        predicted_label = class_names[pred_idx]
        explanation = explain_prediction(predicted_label)
        
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        image_data = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        return templates.TemplateResponse(
             "index.html", 
            {
                "request": request,
                "prediction": class_names[pred_idx],
                "confidence": round(confidence, 4),
                "image_data": image_data,
                "explanation": explanation,
                "error": None,
            },
        )
        
    except Exception as e:
        return templates.TemplateResponse(
             "index.html", 
            {
                "request": request,
                "prediction": None,
                "confidence": None,
                "image_data": None,
                "explanation": None,
                "error": str(e),
            },
        )  
       
@app.post("/predict")
async def predict_api( file: UploadFile = File(...)):
    if model is None:
        return {"error": f"Model not found at {model_path}. Train it first."}
        
    image = Image.open(file.file).convert("RGB")
    image= transform(image).unsqueeze(0).to(device)
        
    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_idx].item()   
        
    predicted_label = class_names[pred_idx]    
        
    return {
        "filename": file.filename,
        "prediction": class_names[pred_idx],
        "confidence": round(confidence, 4),
        "explanation": explain_prediction(predicted_label),
    }       
           