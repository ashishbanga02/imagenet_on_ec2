#    import json
#    import warnings
#    warnings.filterwarnings('ignore')
#    import os
#    import time



import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch_lr_finder import LRFinder
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
import torchvision

print("Libraries imported - ready to use PyTorch", torch.__version__)

def show_image(image, label):
    image = image.permute(1, 2, 0)
    plt.imshow(image.squeeze())
    plt.title(f'Label: {label}')
    plt.show()

    # device
device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
print("Using device:", device)





# Path to your subset
training_folder_name = "./imagenet_train_subset"


transform_train = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4816, 0.4579, 0.4048],
                         std=[0.2694, 0.2630, 0.2732]),
])

if __name__ == '__main__':



    train_dataset = datasets.ImageFolder(training_folder_name, transform=transform_train)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)


    model = models.resnet50(weights=None, num_classes=1000).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.1, weight_decay=1e-2)


    lr_finder = LRFinder(model, optimizer, criterion, device=device)

# Runs 100–200 mini-batches gradually increasing LR
    lr_finder.range_test(
        train_loader,
        end_lr=1,          # can be 1 or even 10
        num_iter=100,      # how many iterations to test
        step_mode="linear"    # exponential increase
    )


    lr_finder.plot(log_lr=True)
    plt.title("Learning Rate Finder (ImageNet Subset)")
    plt.show()


    lr_finder.reset()  # reset model/optimizer after test


