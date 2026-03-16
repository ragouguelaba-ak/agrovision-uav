import os
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader


#Paths
train_dir = "dataset/images/train"
val_dir = "dataset/images/val"
model_path = "models/plantvillage_resnet18.pth"

print("Training directory:", train_dir)
print("Classes found:", os.listdir(train_dir))

#device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

#Transforms
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


#Datasets
train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
print("Classes:", train_dataset.classes)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
print("Classes:", train_dataset.classes)

#Model
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(train_dataset.classes))
model = model.to(device)

#Loss / Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

#Training
epochs = 3

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
    print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss / len(train_loader):.4f}")  
    
#Save model
os.makedirs("models", exist_ok=True)
torch.save({
    "model_state_dict": model.state_dict(),
    "class_names": train_dataset.classes
}, "models/plantvillage_resnet18.pth")

print(f"Model saved to models/plantvillage_resnet18.pth")

 