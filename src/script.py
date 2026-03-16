import os

train_dir = "dataset/images/train"

for root, dirs, files in os.walk(train_dir):
    print(root, len(files))