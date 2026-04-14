import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np

class PneumoniaDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        """
        Args:
            data_dir (string): Directory with all the images (e.g., 'data/train').
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.data_dir = data_dir
        self.transform = transform
        self.classes = ['NORMAL', 'PNEUMONIA']
        self.image_paths = []
        self.labels = []

        for label, class_name in enumerate(self.classes):
            class_dir = os.path.join(self.data_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for img_name in os.listdir(class_dir):
                self.image_paths.append(os.path.join(class_dir, img_name))
                self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Convert to RGB as required by albumentations and pre-trained models
        
        label = self.labels[idx]

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return image, torch.tensor(label, dtype=torch.float32)

def get_transforms(img_size=224):
    """
    Returns train and validation transforms using Albumentations.
    """
    # ImageNet normalization statistics
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.95, 1.05), translate_percent=(-0.05, 0.05), rotate=(-10, 10), p=0.5, border_mode=cv2.BORDER_CONSTANT),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
        A.Normalize(mean=mean, std=std),
        ToTensorV2()
    ])

    val_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2()
    ])

    return train_transform, val_transform

def get_dataloaders(data_base_dir, batch_size=32, num_workers=4, img_size=224):
    """
    Creates DataLoaders for train, validation, and test datasets.
    """
    train_dir = os.path.join(data_base_dir, 'train')
    val_dir = os.path.join(data_base_dir, 'val')
    test_dir = os.path.join(data_base_dir, 'test')

    train_transform, val_transform = get_transforms(img_size=img_size)

    train_dataset = PneumoniaDataset(train_dir, transform=train_transform)
    val_dataset = PneumoniaDataset(val_dir, transform=val_transform)
    test_dataset = PneumoniaDataset(test_dir, transform=val_transform) # Test set uses val_transform (no augmentations)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader

# Example usage to verify functionality
if __name__ == '__main__':
    data_dir = r"d:\projects\pneumonia_detection\data"
    train_loader, val_loader, test_loader = get_dataloaders(data_dir, batch_size=4, num_workers=0)
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    for images, labels in train_loader:
        print(f"Image batch shape: {images.shape}")
        print(f"Labels batch shape: {labels.shape}")
        break
