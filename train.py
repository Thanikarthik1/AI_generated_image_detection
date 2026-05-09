import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os
import time
from tqdm import tqdm

# --- Configuration ---
DATA_DIR = os.path.join('Data', 'real_vs_fake', 'real-vs-fake')
MODEL_SAVE_PATH = os.path.join('models', 'best_ai_detector.pth')
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.0001

def main():
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training initialized on device: {device}")
    if device.type == 'cpu':
        print("WARNING: Training on CPU will take significant time.")

    # --- Data Preparation ---
    # Training augmentations to prevent overfitting
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Validation only normalizes
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("Indexing datasets... (This may take a moment)")
    train_data = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'train'), transform=train_transform)
    val_data = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'valid'), transform=val_transform)

    # num_workers=0 prevents WinError 1114 multiprocessing crashes
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # --- Architecture Setup ---
    # Load EfficientNet-B3
    model = models.efficientnet_b3(weights='DEFAULT')
    
    # Modify the final classification layer for 2 classes (Fake vs Real)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 2)
    model = model.to(device)

    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)

    # --- Training Loop ---
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # --- Training Phase ---
        model.train()
        train_loss, train_correct = 0.0, 0
        
        # Interactive Progress Bar
        train_loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Training]")
        for inputs, labels in train_loop:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += torch.sum(preds == labels.data)
            
            train_loop.set_postfix(loss=loss.item())

        train_epoch_loss = train_loss / len(train_data)
        train_epoch_acc = train_correct.double() / len(train_data)

        # --- Validation Phase ---
        model.eval()
        val_loss, val_correct = 0.0, 0
        
        val_loop = tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Validation]")
        with torch.no_grad():
            for inputs, labels in val_loop:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels.data)

        val_epoch_loss = val_loss / len(val_data)
        val_epoch_acc = val_correct.double() / len(val_data)
        
        # Adjust learning rate based on validation loss
        scheduler.step(val_epoch_loss)

        # --- Epoch Summary ---
        epoch_time = time.time() - start_time
        print(f"\n--- Epoch {epoch+1} Summary ---")
        print(f"Time: {epoch_time:.0f}s")
        print(f"Train Loss: {train_epoch_loss:.4f} | Train Acc: {train_epoch_acc:.4f}")
        print(f"Valid Loss: {val_epoch_loss:.4f} | Valid Acc: {val_epoch_acc:.4f}")

        # Save Best Model
        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(">>> Saved new best model to 'models/' directory!\n")
        else:
            print("\n")

if __name__ == '__main__':
    main()