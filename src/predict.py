import torch
from torch import nn
from torchvision import transforms, models
from PIL import Image
import sys

model_path = "models/plantvillage_resnet18.pth"
image_path = sys.argv[1]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(model_path, map_location=device)
classes = checkpoint["classes"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

image = Image.open(image_path).convert("RGB")
tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    outputs = model(tensor)
    _, predicted = torch.max(outputs, 1)
    
print("Predicted class:", classes[predicted.item()])    