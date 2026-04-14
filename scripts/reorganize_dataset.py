import os
import shutil
import random
from tqdm import tqdm

def reorganize_dataset(src_dir, dst_root, split_ratio=(0.7, 0.15, 0.15)):
    # 1. Collect all images and group by base name and class
    # base_name is everything before _aug_
    
    all_data = {'NORMAL': {}, 'PNEUMONIA': {}}
    
    print("Scanning source directory...")
    for split in ['train', 'val', 'test']:
        for cls in ['NORMAL', 'PNEUMONIA']:
            curr_dir = os.path.join(src_dir, split, cls)
            if not os.path.exists(curr_dir):
                continue
            
            for f in os.listdir(curr_dir):
                full_path = os.path.join(curr_dir, f)
                if not os.path.isfile(full_path):
                    continue
                
                base_name = f.split('_aug_')[0] if '_aug_' in f else f
                if base_name not in all_data[cls]:
                    all_data[cls][base_name] = []
                all_data[cls][base_name].append(full_path)

    # 2. Shuffling and splitting
    for cls in ['NORMAL', 'PNEUMONIA']:
        bases = list(all_data[cls].keys())
        random.seed(42) # For reproducibility
        random.shuffle(bases)
        
        n = len(bases)
        n_train = int(n * split_ratio[0])
        n_val = int(n * split_ratio[1])
        
        splits = {
            'train': bases[:n_train],
            'val': bases[n_train:n_train + n_val],
            'test': bases[n_train + n_val:]
        }
        
        print(f"Class {cls}: Total base images: {n}")
        print(f"  Train: {len(splits['train'])}")
        print(f"  Val:   {len(splits['val'])}")
        print(f"  Test:  {len(splits['test'])}")
        
        # 3. Create directories and copy files
        for split_name, base_list in splits.items():
            dst_dir = os.path.join(dst_root, split_name, cls)
            os.makedirs(dst_dir, exist_ok=True)
            
            for base in tqdm(base_list, desc=f"Moving {split_name}/{cls}"):
                for file_path in all_data[cls][base]:
                    # Move files to new location
                    dst_path = os.path.join(dst_dir, os.path.basename(file_path))
                    # Use shutil.copy2 or move. Moving is faster.
                    shutil.move(file_path, dst_path)

if __name__ == '__main__':
    src = r"d:\projects\pneumonia_detection\data"
    dst = r"d:\projects\pneumonia_detection\data_v2"
    
    # Ensure dst doesn't exist to avoid mess
    if os.path.exists(dst):
        print(f"Removing existing {dst}...")
        shutil.rmtree(dst)
        
    reorganize_dataset(src, dst)
    print("Reorganization complete.")
