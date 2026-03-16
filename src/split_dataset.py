import os
import shutil
import random

source_dir = "PlantVillage"
train_dir = "dataset/images/train"
val_dir = "dataset/images/val"

split_ratio = 0.8 #80% train, 20% validation

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

for class_name in os.listdir(source_dir):
    class_path = os.path.join(source_dir, class_name)
    
    if not os.path.isdir(class_path):
        continue
    
    images = [
        f for f in os.listdir(class_path)
        if os.path.isfile(os.path.join(class_path, f))
        and f.lower().endswith(VALID_EXTENSIONS)
    ]
    
    if not images:
        print(f"Skipping {class_name}: no image files found")
        continue
    
    random.shuffle(images)
    
    split_index = int(len(images) * split_ratio)
    
    train_images = images[:split_index]
    val_images = images[split_index:]
    
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)
    
    for img in train_images:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(train_dir, class_name, img),
        )
    
    for img in val_images:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(val_dir, class_name, img),
        )    

print("Dataset successfully split into train and validation folders.")