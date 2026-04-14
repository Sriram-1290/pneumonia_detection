import os

data_dir = r"d:\projects\pneumonia_detection\data_v2"
splits = ['train', 'val', 'test']
classes = ['NORMAL', 'PNEUMONIA']

all_bases = {}

for split in splits:
    for cls in classes:
        path = os.path.join(data_dir, split, cls)
        if os.path.exists(path):
            files = os.listdir(path)
            # Remove _aug_ part if present to get the "base" image
            bases = set()
            for f in files:
                base = f.split('_aug_')[0] if '_aug_' in f else f
                bases.add(base)
            all_bases[f"{split}/{cls}"] = bases

print("Checking for leakage (overlap of base images across splits):")
keys = list(all_bases.keys())
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        k1, k2 = keys[i], keys[j]
        # Only check same-class overlap across different splits
        cls1 = k1.split('/')[1]
        cls2 = k2.split('/')[1]
        if cls1 == cls2:
            overlap = all_bases[k1].intersection(all_bases[k2])
            if overlap:
                print(f"Overlap between {k1} and {k2}: {len(overlap)} base images")
            else:
                print(f"No overlap between {k1} and {k2}")
