import os
import glob
import requests
from typing import List, Dict, Any

import requests

API_URL = "http://127.0.0.1:8000/predict"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

candidate_roots = [
    os.path.join(BASE_DIR, "demo-images"),
    os.path.join(BASE_DIR, "demo-images"),
    os.path.join(BASE_DIR, "src", "demo-images"),
    os.path.join(BASE_DIR, "src", "demo-images"),
]

images_pattern = []

for root in candidate_roots:
    if os.path.isdir(root):
        for pattern in ["healthy/*", "unhealthy/*"]:
            images_pattern.extend(glob.glob(os.path.join(root, pattern)))

images_pattern = [
    p for p in images_pattern
    if os.path.isfile(p) and p.lower().endswith((".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"))
]

def collect_images() -> List[str]:
    images: List[str] = []
    for pattern in images_pattern:
        images.extend(glob.glob(pattern))
    return sorted(images)

def predict_image(image_path: str) -> Dict[str, Any]:
    with open(image_path, "rb") as f:
        files = {"file": (os.path.basename(image_path), f, "image/jpeg")}
        response = requests.post(API_URL, files=files, timeout=60)
        response.raise_for_status()
        return response.json()
    
def build_rows(images: List[str]) -> List[Dict[str, str]]:
    rows = []
    
    for image_path in images_pattern:
        try:
            result = predict_image(image_path)
            
            prediction = str(result.get("prediction", "N/A"))
            confidence = result.get("confidence", "N/A")
            
            if isinstance(confidence, (int, float)):
                confidence = f"{confidence:.2f}"
            else:
                confidence = str(confidence)
                
            rows.append(
                {
                    "image": os.path.basename(image_path),
                    "prediction": prediction,
                    "confidence": confidence,
                }
            )
        except Exception as e:
            rows.append(
                {
                    "image": os.path.basename(image_path),
                    "prediction": f"ERROR: {e}",
                    "confidence": "-",
                }
            )   
            
    return rows

def print_report(rows: List[Dict[str, str]]) -> None:
    image_width = max([len("Image")] + [len(r["image"]) for r in rows])
    pred_width = max([len("Image")] + [len(r["image"]) for r in rows]) 
    conf_width = max([len("Image")] + [len(r["image"]) for r in rows])
    
    title = "Demo Results"
    print(title)
    print()
    
    header = (
        f"{'Image'.ljust(image_width)} "
        f"{'Prediction'.ljust(pred_width)} "
        f"{'Confidence'.ljust(conf_width)} "
    )
    print(header)
    print("-" * len(header))
    
    for row in rows:
        print(
            f"{row['image'].ljust(image_width)} "
            f"{row['prediction'].ljust(image_width)} "
            f"{row['confidence'].ljust(image_width)} "
        )
        
def save_markdown_report(rows: List[Dict[str, str]], output_path: str = "demo_report.md") -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Demo Results\n\n")
        f.write("| Image | Prediction | Confidence |\n")
        f.write("|---|---|---|\n")
        for row in rows:
            f.write(f"| {row['image']} | {row['prediction']} | {row['confidence']} |\n")        
            
if __name__ == "__main__":
    images = collect_images()
    
    if not images_pattern:
        print("No demo images found in demo-images/healthy or demo-images/unhealthy.")
        raise SystemExit(1)
    
    rows = build_rows(images_pattern)
    print_report(rows)
    save_markdown_report(rows)
    print("\nSaved markdown report to demo_report.md")          