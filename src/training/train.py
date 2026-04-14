import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
import sys
from pathlib import Path

# Add project root to sys.path for absolute imports
root_path = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(root_path))

from src.core.data_loader import get_dataloaders
from src.core.model import PneumoniaModel
from tqdm import tqdm
import matplotlib.pyplot as plt

def train_model(data_dir, num_epochs=10, batch_size=8, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Data
    train_loader, val_loader, test_loader = get_dataloaders(data_dir, batch_size=batch_size, num_workers=4)

    # Calculate pos_weight for BCEWithLogitsLoss due to medical nature 
    # (Though dataset is balanced, it's good practice. Here pos=neg, so pos_weight=1.0)
    # However we can slightly prioritize recall if needed, but we'll stick to 1.0 for now.
    
    model = PneumoniaModel(use_densenet=True, pretrained=True).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.1)

    best_val_loss = float('inf')
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Train")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            correct += (preds == labels).float().sum().item()
            total += labels.size(0)
            
            loop.set_postfix(loss=loss.item())

        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_acc = correct / total
        train_losses.append(epoch_train_loss)
        train_accs.append(epoch_train_acc)

        # Validation
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Val"):
                images, labels = images.to(device), labels.to(device).unsqueeze(1)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_running_loss += loss.item() * images.size(0)
                preds = (torch.sigmoid(outputs) >= 0.5).float()
                val_correct += (preds == labels).float().sum().item()
                val_total += labels.size(0)

        epoch_val_loss = val_running_loss / len(val_loader.dataset)
        epoch_val_acc = val_correct / val_total
        val_losses.append(epoch_val_loss)
        val_accs.append(epoch_val_acc)

        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.4f} | Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.4f}")

        scheduler.step(epoch_val_loss)

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            os.makedirs("outputs/models", exist_ok=True)
            torch.save(model.state_dict(), "outputs/models/best_model.pth")
            print("=> Saved new best model to outputs/models/best_model.pth")

    # Plot metrics
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.legend()
    plt.title('Loss over Epochs')

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Acc')
    plt.plot(val_accs, label='Val Acc')
    plt.legend()
    plt.title('Accuracy over Epochs')
    
    os.makedirs("outputs/plots", exist_ok=True)
    plt.savefig('outputs/plots/training_history.png')
    print("Training finished. History saved to outputs/plots/training_history.png")

if __name__ == '__main__':
    data_dir = r"d:\projects\pneumonia_detection\data"
    # We will run 1 epoch just to test the loop if requested, otherwise standard run.
    train_model(data_dir, num_epochs=10, batch_size=8, lr=1e-4)
