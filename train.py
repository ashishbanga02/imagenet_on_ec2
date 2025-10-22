import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split, Subset
import torchvision.models as models
import matplotlib.pyplot as plt
import numpy as np
import time
import os
from tqdm import tqdm

# --- Configuration ---
NUM_CLASSES = 1000 # Your subset has 1000 classes
BATCH_SIZE = 100 # Adjust based on GPU memory. On g4dn.xlarge (16GB), 32-64 might be possible.
NUM_EPOCHS = 100
MAX_LR = 1.91e-1 # Maximum learning rate for OneCycleLR. You'd need to tune this (e.g., with LR Finder).
              # Starting with a reasonable guess for AdamW for training from scratch.

# Define ImageNet mean and std

IMAGENET_MEAN = [0.4816, 0.4579, 0.4048]
IMAGENET_STD = [0.2694, 0.2630, 0.2732]

# --- Transforms ---
base_transforms = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

train_augment_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=IMAGENET_MEAN)
])

val_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

# --- Custom Dataset Wrapper (for training data, returns augmented, label, global_index) ---
class TransformedSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
        self.indices = subset.indices # Store the original indices

    def __getitem__(self, index_in_subset):
        x_pil, y = self.subset[index_in_subset] # Get raw PIL image
        
        # Apply the transformation for this subset
        if self.transform:
            x = self.transform(x_pil)
        else: # If no transform is given, convert to tensor and normalize as a default for model
            x = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])(x_pil)
        
        # Also return the global index for retrieving the raw image for comparison
        global_index = self.indices[index_in_subset]
        return x, y, global_index # Return augmented image, label, and global index

    def __len__(self):
        return len(self.subset)

# --- Simple Transformed Subset (for validation data, returns only transformed, label) ---
class SimpleTransformedSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y
    def __len__(self):
        return len(self.subset)

# --- Data Loading and Segregation ---
training_folder_name = "./imagenet_train_subset" # MAKE SURE THIS PATH IS CORRECT

try:
    full_dataset = ImageFolder(training_folder_name)
    print(f"Successfully loaded dataset from: {training_folder_name}")
    print(f"Found {len(full_dataset.classes)} classes.")
except Exception as e:
    print(f"Error loading ImageFolder from '{training_folder_name}': {e}")
    print("Please ensure the path is correct and contains class subfolders.")
    print("Example structure: imagenet_train_subset/class_1/*.jpg, imagenet_train_subset/class_2/*.jpg")
    exit()

train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_subset, val_subset = random_split(full_dataset, [train_size, val_size])

train_dataset_final = TransformedSubset(train_subset, transform=train_augment_transforms)
val_dataset_final = SimpleTransformedSubset(val_subset, transform=val_transforms)

train_loader = DataLoader(train_dataset_final, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset_final, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

print(f"\nTotal images in dataset: {len(full_dataset)}")
print(f"Training images in loader: {len(train_dataset_final)} (from {len(train_subset)} in subset)")
print(f"Validation images in loader: {len(val_dataset_final)} (from {len(val_subset)} in subset)")
print(f"Number of training batches: {len(train_loader)}")
print(f"Number of validation batches: {len(val_loader)}")

# --- Model Setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load an untrained ResNet50 model
model = models.resnet50(weights=None) # Train from scratch

# Modify the final classification layer for your 1000 classes
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, NUM_CLASSES)
model = model.to(device)

# --- Loss Function and Optimizer ---
criterion = nn.CrossEntropyLoss()
#optimizer = optim.AdamW(model.parameters(), lr=MAX_LR) # AdamW is a good choice for training from scratch
optimizer = optim.SGD(model.parameters(), lr=MAX_LR, momentum=0.9, weight_decay=1e-4) # Added momentum and weight_decay for SGD

# --- Learning Rate Scheduler: OneCycleLR ---
# total_steps is usually len(train_loader) * NUM_EPOCHS
total_steps = len(train_loader) * NUM_EPOCHS


scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=MAX_LR,
    steps_per_epoch=len(train_loader),
    epochs=NUM_EPOCHS,
    anneal_strategy='linear',        # Cosine annealing for the ramp-down
    cycle_momentum=True,          # Cycle momentum along with LR

    # Your specific requirements:
    div_factor=10,                # Initial LR = max_lr / 10 (e.g., 1/10th of max_lr)
    pct_start=0.45,                # Ramp-up to max_lr over 90% of the total steps
                                  # This means the main cycle (ramp-up + ramp-down) will take 90% of epochs
                                  # The final "annihilation" happens in the last 10%
    final_div_factor=10          # Final LR = (initial_lr / 100) or (max_lr / div_factor / final_div_factor)
                                  # This makes the final LR 1/100th of the initial LR,
                                  # which is (1/10) * (1/100) = 1/1000th of max_lr.
)

MAX_LR = 0.01  # the peak LR you passed
DIV_FACTOR = 5
FINAL_DIV_FACTOR = 100

def GetCorrectPredCount(pPrediction, pLabels):
    return pPrediction.argmax(dim=1).eq(pLabels).sum().item()

def train(model, device, train_loader, optimizer, criterion, scheduler):
    model.train()
    correct, processed, train_loss = 0, 0, 0
    pbar = tqdm(train_loader)
    for batch_idx, batch in enumerate(pbar):
        data, target = batch[:2]               # take only first 2 values
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        pred = model(data)
        loss = criterion(pred, target)
        train_loss += loss.item()
        loss.backward()
        optimizer.step()
        scheduler.step()
        correct += GetCorrectPredCount(pred, target)
        processed += len(data)
        pbar.set_description(f"Loss={loss.item():.4f} Acc={100*correct/processed:0.2f}")
    train_acc.append(100*correct/processed)
    train_losses.append(train_loss/len(train_loader))

def test(model, device, test_loader, criterion):
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            correct += GetCorrectPredCount(output, target)
    avg_loss = test_loss / len(test_loader)
    acc = 100. * correct / len(test_loader.dataset)
    test_losses.append(avg_loss)
    test_acc.append(acc)
    print(f"Test: Avg Loss={avg_loss:.4f}, Accuracy={acc:.2f}%")
    return avg_loss, acc


if __name__ == "__main__":
    print("Starting Training...")
    for epoch in range(1, 101):
        print(f"Epoch {epoch}")
        train(model, device, train_loader, optimizer, criterion, scheduler)
        test(model, device, test_loader, criterion)
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")



