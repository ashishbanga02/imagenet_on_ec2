import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset
import torch.nn.functional as F

# -----------------------------
# 1. Initialize distributed
# -----------------------------
dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)

IMAGENET_MEAN = [0.4816, 0.4579, 0.4048]
IMAGENET_STD = [0.2694, 0.2630, 0.2732]


class ImageNetValDataset(Dataset):
    def __init__(self, img_folder, label_file, transform=None):
        self.img_folder = img_folder
        self.transform = transform

        # Read validation labels
        with open(label_file, 'r') as f:
            # Each line contains a class ID (1–1000)
            self.labels = [int(line.strip()) - 1 for line in f.readlines()]

        # Get sorted image list (ImageNet val files are sequentially numbered)
        self.image_files = sorted(
            [os.path.join(img_folder, fname) for fname in os.listdir(img_folder)
             if fname.endswith(".JPEG")]
        )

        assert len(self.image_files) == len(self.labels), \
            f"Number of images ({len(self.image_files)}) and labels ({len(self.labels)}) don't match!"

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label = self.labels[idx]

        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

val_img_folder = "./ILSVRC/Data/CLS-LOC/val"
val_label_file = "./ILSVRC/Imagesets/CLS-LOC/val.txt"
training_folder_name = "ILSVRC/Data/CLS-LOC/train" # MAKE SURE THIS PATH IS CORRECT







# -----------------------------
# Train dataset and dataloader
# -----------------------------
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=IMAGENET_MEAN)
])

train_dataset = torchvision.datasets.ImageFolder(
    root=training_folder_name,
    transform=train_transforms
)

# Use distributed sampler if in DDP mode
if torch.distributed.is_initialized():
    train_sampler = DistributedSampler(train_dataset)
else:
    train_sampler = None

train_loader = DataLoader(
    train_dataset,
    batch_size=128,  # per GPU
    sampler=train_sampler,
    shuffle=(train_sampler is None),
    num_workers=8,
    pin_memory=True,
    prefetch_factor=2,
    persistent_workers=True
)


# -----------------------------
# Validation dataset and dataloader
# -----------------------------
val_transformation = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_dataset = ImageNetValDataset(
    img_folder=val_img_folder,
    label_file=val_label_file,
    transform=val_transformation
)

if torch.distributed.is_initialized():
    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=torch.distributed.get_world_size(),
        rank=torch.distributed.get_rank(),
        shuffle=False,
        drop_last=False
    )
else:
    val_sampler = None

val_loader = DataLoader(
    val_dataset,
    batch_size=128,
    sampler=val_sampler,
    shuffle=(val_sampler is None),
    num_workers=8,
    pin_memory=True
)
# -----------------------------
# 3. Model
# -----------------------------
model = resnet50(weights=None, num_classes=1000).to(device)
model = DDP(model, device_ids=[local_rank])

# -----------------------------
# 4. Optimizer + Scheduler
# -----------------------------
MAX_LR = 1.91e-1
DIV_FACTOR = 5
FINAL_DIV_FACTOR = 100
EPOCHS = 100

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

# -----------------------------
# 5. Loss + AMP scaler
# -----------------------------
criterion = nn.CrossEntropyLoss()
scaler = torch.cuda.amp.GradScaler()

# -----------------------------
# 6. Checkpointing
# -----------------------------
def save_checkpoint(model, optimizer, scheduler, epoch, path):
    if dist.get_rank() == 0:  # only save from master process
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict()
        }, path)

# -----------------------------
# 7. Training loop
# -----------------------------
def train_one_epoch(epoch):
    model.train()
    train_sampler.set_epoch(epoch)
    running_loss = 0.0
    correct, total = 0, 0
    pbar = tqdm(train_loader, disable=(local_rank != 0))

    step_counter = 0
    total_steps = len(train_loader) * NUM_EPOCHS

    # Gradient Perturbation config
    base_std = 0.1       # peak noise amplitude
    decay_rate = 0.55    # base decay for noise

    for batch_idx, (data, target) in enumerate(pbar):
        global_step = epoch * len(train_loader) + batch_idx
        phase_progress = global_step / total_steps

        data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        # Forward pass with AMP
        with torch.cuda.amp.autocast():
            outputs = model(data)
            loss = criterion(outputs, target)

        # Backward pass
        scaler.scale(loss).backward()

        # ---- Phase-aware Gradient Perturbation ----
        step_counter += 1
        base_decay = base_std / ((1 + step_counter) ** decay_rate)

        # Determine phase (warmup, ramp-down, annihilation)
        if phase_progress < scheduler.pct_start:
            # Warmup phase
            phase_factor = phase_progress / scheduler.pct_start
            noise_scale = phase_factor  # increases linearly
        elif phase_progress < 1 - 0.1:  # ramp-down 45%
            noise_scale = 0.5            # moderate constant noise
        else:
            # Final annihilation
            noise_scale = 0.1             # minimal noise

        noise_std = base_decay * noise_scale

        # Apply gradient noise
        for p in model.parameters():
            if p.grad is not None:
                if scaler.is_enabled():
                    p.grad = p.grad / scaler.get_scale()
                p.grad.add_(torch.randn_like(p.grad) * noise_std)

        # Optimizer step
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        # Metrics
        running_loss += loss.item() * data.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == target).item()
        total += data.size(0)

        if local_rank == 0:
            pbar.set_description(
                f"Epoch {epoch} | Loss: {running_loss/total:.4f} | Acc: {100*correct/total:.2f}% | σ={noise_std:.5f}"
            )

    # Save checkpoint only on rank 0
    if local_rank == 0:
        save_checkpoint(model, optimizer, scheduler, epoch, f"checkpoint_epoch_{epoch}.pth")

    return running_loss / total, 100 * correct / total




# Lists to store metrics for later plotting
test_losses = []
test_acc = []
test_top5_acc = []  # optional, ImageNet often reports Top-5

def test(model, device, val_loader, criterion, epoch):
    model.eval()
    correct_top1, correct_top5, total, test_loss = 0, 0, 0, 0
    pbar = tqdm(val_loader, desc=f"Validation Epoch {epoch+1}", leave=False)

    with torch.no_grad():
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            loss = criterion(outputs, target)
            test_loss += loss.item()

            # Compute Top-1 accuracy
            _, pred_top1 = outputs.max(1)
            correct_top1 += pred_top1.eq(target).sum().item()

            # Compute Top-5 accuracy
            _, pred_top5 = outputs.topk(5, 1, True, True)
            correct_top5 += sum(target[i] in pred_top5[i] for i in range(len(target)))

            total += target.size(0)
            acc1 = 100.0 * correct_top1 / total
            acc5 = 100.0 * correct_top5 / total
            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Top-1 Acc": f"{acc1:.2f}%", "Top-5 Acc": f"{acc5:.2f}%"})

    avg_loss = test_loss / len(val_loader)
    acc1 = 100.0 * correct_top1 / total
    acc5 = 100.0 * correct_top5 / total

    test_losses.append(avg_loss)
    test_acc.append(acc1)
    test_top5_acc.append(acc5)

    print(f"\n✅ Validation Results — Epoch {epoch+1}")
    print(f"   Avg Loss     : {avg_loss:.4f}")
    print(f"   Top-1 Acc (%) : {acc1:.2f}")
    print(f"   Top-5 Acc (%) : {acc5:.2f}\n")

    return avg_loss, acc1, acc5


# -----------------------------
# 8. Main training
# -----------------------------
for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(epoch)
    val_loss, val_acc1, val_acc5 = test(model, device, val_loader, criterion, epoch)
    if local_rank == 0:
        print(f"Epoch {epoch} Summary: Loss={train_loss:.4f} Train Acc={train_acc:.2f}%  Val Acc(top1)={val_acc1:.2f}%")
