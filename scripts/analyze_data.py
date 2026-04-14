import os

data_dir = r"d:\projects\pneumonia_detection\data"
distribution = {}

for root, dirs, files in os.walk(data_dir):
    if not dirs:  # This is a leaf directory
        rel_path = os.path.relpath(root, data_dir)
        distribution[rel_path] = len(files)

print("Dataset Distribution:")
for folder, count in distribution.items():
    print(f"{folder}: {count}")
