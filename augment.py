import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split, Subset
import matplotlib.pyplot as plt
import numpy as np
import torchvision
# No need for PIL.Image if ImageFolder handles it

# Define ImageNet mean and std for normalization and RandomErasing
IMAGENET_MEAN = [0.4816, 0.4579, 0.4048]
IMAGENET_STD = [0.2694, 0.2630, 0.2732]


# Define augmentation transforms
# For training:
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)), # ResNet50 expects 224x224 input
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),     # Rotate by +/- 15 degrees
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),             # Converts PIL Image or numpy.ndarray to Tensor
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), # ImageNet mean/std
    # Add RandomErasing here, filling with mean values
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=IMAGENET_MEAN)
])

# For validation/testing (no random augmentations)
val_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

# --- Custom Dataset Wrapper for applying transforms to Subsets ---
class TransformedSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        # The original dataset (ImageFolder) returns (image, label)
        # Apply the subset's index to get the raw data
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x) # Apply the specified transform
        return x, y

    def __len__(self):
        return len(self.subset)

# --- Data Loading and Segregation ---

# Path to your ImageNet subset
# IMPORTANT: Make sure 'training_folder_name' exists and contains your class subfolders
training_folder_name = "./imagenet_train_subset" # e.g., './imagenet_train_subset/n01440764/'

# Load the full dataset first without any transformations
# ImageFolder expects a root directory with subdirectories for each class.
try:
    full_dataset = ImageFolder(training_folder_name)
    print(f"Successfully loaded dataset from: {training_folder_name}")
    print(f"Found {len(full_dataset.classes)} classes.")
except Exception as e:
    print(f"Error loading ImageFolder from '{training_folder_name}': {e}")
    print("Please ensure the path is correct and contains class subfolders.")
    print("Example structure: imagenet_train_subset/class_1/*.jpg, imagenet_train_subset/class_2/*.jpg")
    # Exit or handle gracefully if dataset cannot be loaded
    exit()


# Calculate split sizes (80% training, 20% validation)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

# Perform the random split
# random_split returns Subset objects, not ImageFolder objects directly.
train_subset, val_subset = random_split(full_dataset, [train_size, val_size])

# Wrap the subsets with our custom TransformedSubset to apply distinct transforms
train_dataset_final = TransformedSubset(train_subset, transform=train_transforms)
val_dataset_final = TransformedSubset(val_subset, transform=val_transforms)

# Create DataLoaders
train_loader = DataLoader(train_dataset_final, batch_size=32, shuffle=True, num_workers=4) # Use more workers for speed
val_loader = DataLoader(val_dataset_final, batch_size=32, shuffle=False, num_workers=4) # Use more workers for speed

print(f"\nTotal images in dataset: {len(full_dataset)}")
print(f"Training images in loader: {len(train_dataset_final)} (from {len(train_subset)} in subset)")
print(f"Validation images in loader: {len(val_dataset_final)} (from {len(val_subset)} in subset)")
print(f"Number of training batches: {len(train_loader)}")
print(f"Number of validation batches: {len(val_loader)}")

# --- Visualization (Optional) ---
# Function to denormalize and display an image


# Get a batch of training data to show augmented images

# --- Visualization (Optional) ---
# Function to denormalize and display an image
def imshow(inp, title=None, ax=None): # Added ax parameter for easier plotting
    """Imshow for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    
    if ax is None:
        plt.imshow(inp)
        if title is not None:
            plt.title(title)
        plt.axis('off')
    else:
        ax.imshow(inp)
        if title is not None:
            ax.set_title(title)
        ax.axis('off')




if __name__ == '__main__':

    # Get a batch of training data to show augmented images
    print("\nDisplaying a batch of augmented training images:")
    try:
        inputs, classes = next(iter(train_loader))
        fig = plt.figure(figsize=(12, 6))
        fig.suptitle("Augmented Training Images (with RandomResizedCrop, RandomErasing)", fontsize=16)
        for i in range(min(8, inputs.shape[0])): # Display up to 8 images
            ax = fig.add_subplot(2, 4, i + 1)
            # Fix here: Use the class index to get the actual class name
            imshow(inputs[i], title=full_dataset.classes[classes[i]])
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()
    except StopIteration:
        print("No data in train_loader. Check your dataset path and splits.")

    # Get a batch of validation data to show non-augmented images
    print("\nDisplaying a batch of validation images (resized, center cropped):")
    try:
        inputs, classes = next(iter(val_loader))
        fig = plt.figure(figsize=(12, 6))
        fig.suptitle("Validation Images (Resized, Center Cropped)", fontsize=16)
        for i in range(min(8, inputs.shape[0])): # Display up to 8 images
            ax = fig.add_subplot(2, 4, i + 1)
            # Fix here: Use the class index to get the actual class name
            imshow(inputs[i], title=full_dataset.classes[classes[i]])
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()
    except StopIteration:
        print("No data in val_loader. Check your dataset path and splits.")







