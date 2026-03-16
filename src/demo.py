import requests
import glob
import os

url = "http://127.0.0.1:8000/predict"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
healthy_pattern = os.path.join(BASE_DIR, "demo-images", "healthy", "*")
unhealthy_pattern = os.path.join(BASE_DIR, "demo-images", "unhealthy", "*")

images = []
images.extend(glob.glob(healthy_pattern))
images.extend(glob.glob(unhealthy_pattern))

valid_ext = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
images = [img for img in images if img.endswith(valid_ext)]

if not images:
    print("No demo images found")
    print("Checked:")
    print(healthy_pattern)
    print(unhealthy_pattern)
    exit()
    

for img in images:    
    print("\nTesting:", img)
    
    files = {"file": open(img, "rb")}
    response = requests.post(url, files=files)
    
    print(response.json())