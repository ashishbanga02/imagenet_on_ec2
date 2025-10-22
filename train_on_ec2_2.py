import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import torchvision
from torchvision import transforms
from tqdm import tqdm
from PIL import Image

# --------------------------
# Distributed setup
# --------------------------
local_rank = int(os.environ["LOCAL_RANK"])
dist.init_process_group(backend="nccl", init_method="env://")
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)

# --------------------------
# Paths and parameters
# --------------------------
train_dir = "./ILSVRC/Data/CLS-LOC/train"
val_img_folder = "./ILSVRC/Data/CLS-LOC/val"
val_label_file = "./ILSVRC/Imagesets/CLS-LOC/val.txt"

NUM_EPOCHS = 100
PER_GPU_BATCH = 128
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MAX_LR = 0.1

# --------------------------
# Validation Dataset
# --------------------------
class ImageNetValDataset(Dataset):
    def __init__(self, img_folder, label_file, transform=None):
        self.img_folder = img_folder
        self.transform = transform
        with open(label_file, 'r') as f:
            self.labels = [int(line.strip()) - 1 for line in f.readlines()]
        self.image_files = sorted(
            [os.path.join(img_folder, fname) for fname in os.listdir(img_folder)
             if fname.endswith(".JPEG")]
        )
        assert len(self.image_files) == len(self.labels), \
            f"Images ({len(self.image_files)}) and labels ({len(self.labels)}) mismatch!"

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img = Image.open(self.image_files[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

# --------------------------
# Transforms
# --------------------------
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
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

# --------------------------
# Datasets & Distributed Samplers
# --------------------------
train_dataset = torchvision.datasets.ImageFolder(root=train_dir, transform=train_transforms)
train_sampler = DistributedSampler(train_dataset)
train_loader = DataLoader(
    train_dataset, batch_size=PER_GPU_BATCH, sampler=train_sampler,
    num_workers=8, pin_memory=True, prefetch_factor=2, persistent_workers=True
)

val_dataset = ImageNetValDataset(img_folder=val_img_folder, label_file=val_label_file, transform=val_transforms)
val_sampler = DistributedSampler(val_dataset, shuffle=False)
val_loader = DataLoader(val_dataset, batch_size=PER_GPU_BATCH, sampler=val_sampler,
                        num_workers=8, pin_memory=True)

# --------------------------
# Model, Optimizer, Scheduler
# --------------------------
model = torchvision.models.resnet50(weights=None).to(device)
model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)

optimizer = optim.SGD(model.parameters(), lr=MAX_LR, momentum=0.9, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=MAX_LR,
    steps_per_epoch=len(train_loader),
    epochs=NUM_EPOCHS,
    anneal_strategy='linear',
    cycle_momentum=True,
    div_factor=10,
    pct_start=0.45,
    final_div_factor=100
)
criterion = nn.CrossEntropyLoss()

from torch.cuda.amp import GradScaler
scaler = GradScaler()

# --------------------------
# Checkpointing
# --------------------------
def save_checkpoint(model, optimizer, scheduler, epoch, path):
    if dist.get_rank() == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict()
        }, path)

# --------------------------
# Training with Gradient Perturbation
# --------------------------
def train_one_epoch(epoch):
    model.train()
    train_sampler.set_epoch(epoch)
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(train_loader, disable=(local_rank != 0))

    step_counter = 0
    total_steps = len(train_loader) * NUM_EPOCHS

    base_std = 0.1
    decay_rate = 0.55

    for batch_idx, (data, target) in enumerate(pbar):
        global_step = epoch * len(train_loader) + batch_idx
        phase_progress = global_step / total_steps

        data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast():
            outputs = model(data)
            loss = criterion(outputs, target)

        scaler.scale(loss).backward()

        # Phase-aware Gradient Perturbation
        step_counter += 1
        base_decay_val = base_std / ((1 + step_counter) ** decay_rate)

        if phase_progress < scheduler.pct_start:         # Warmup
            phase_factor = phase_progress / scheduler.pct_start
            noise_scale = phase_factor
        elif phase_progress < 1 - 0.1:                  # Ramp-down
            noise_scale = 0.5
        else:                                           # Annihilation
            noise_scale = 0.1

        noise_std = base_decay_val * noise_scale

        for p in model.parameters():
            if p.grad is not None:
                if scaler.is_enabled():
                    p.grad = p.grad / scaler.get_scale()
                p.grad.add_(torch.randn_like(p.grad) * noise_std)

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running_loss += loss.item() * data.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == target).item()
        total += data.size(0)

        if local_rank == 0:
            pbar.set_description(
                f"Epoch {epoch} | Loss: {running_loss/total:.4f} | Acc: {100*correct/total:.2f}% | σ={noise_std:.5f}"
            )

    save_checkpoint(model, optimizer, scheduler, epoch, f"checkpoint_epoch_{epoch}.pth")
    return running_loss / total, 100 * correct / total

# --------------------------
# Validation Function
# --------------------------
@torch.no_grad()
def validate(epoch):
    model.eval()
    val_sampler.set_epoch(epoch)
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(val_loader, disable=(local_rank != 0))
    for data, target in pbar:
        data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
        with torch.cuda.amp.autocast():
            outputs = model(data)
            loss = criterion(outputs, target)

        running_loss += loss.item() * data.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == target).item()
        total += data.size(0)

        if local_rank == 0:
            pbar.set_description(f"Validation Epoch {epoch} | Loss: {running_loss/total:.4f} | Acc: {100*correct/total:.2f}%")
    return running_loss / total, 100 * correct / total

# --------------------------
# Main Training Loop
# --------------------------
for epoch in range(NUM_EPOCHS):
    train_loss, train_acc = train_one_epoch(epoch)
    val_loss, val_acc = validate(epoch)

    if local_rank == 0:
        print(f"Epoch {epoch} summary: Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%")
