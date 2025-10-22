import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import boto3

# ------------------ ARGUMENTS ------------------
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=str, required=True, help='Path to ImageNet dataset root')
parser.add_argument('--epochs', type=int, default=90)
parser.add_argument('--batch-size', type=int, default=128)
parser.add_argument('--workers', type=int, default=8)
parser.add_argument('--save-dir', type=str, default='./checkpoints')
parser.add_argument('--save-interval-steps', type=int, default=2000)
parser.add_argument('--s3-bucket', type=str, default=None)
parser.add_argument('--s3-prefix', type=str, default='')
args = parser.parse_args()

# ------------------ DDP SETUP ------------------
def setup_distributed():
    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    dist.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    return rank, world_size

# ------------------ DATA ------------------
def get_loaders(data_path, batch_size, workers):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    train_dataset = torchvision.datasets.ImageFolder(os.path.join(data_path, 'train'), transform=train_transform)
    val_dataset = torchvision.datasets.ImageFolder(os.path.join(data_path, 'val'), transform=val_transform)

    rank, world_size = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler,
                              num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=workers, pin_memory=True)
    return train_loader, val_loader

# ------------------ CHECKPOINT ------------------
def save_checkpoint(state, step, save_dir, s3_bucket=None, s3_prefix=''):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f'checkpoint_step_{step}.pt')
    torch.save(state, path)
    if s3_bucket:
        s3 = boto3.client('s3')
        s3_key = os.path.join(s3_prefix, os.path.basename(path))
        s3.upload_file(path, s3_bucket, s3_key)
        print(f"[INFO] Uploaded checkpoint to s3://{s3_bucket}/{s3_key}")

# ------------------ TRAINING ------------------
def train(rank, world_size):
    torch.manual_seed(42)
    device = torch.device('cuda', rank % torch.cuda.device_count())

    train_loader, val_loader = get_loaders(args.data, args.batch_size, args.workers)
    model = models.resnet50(pretrained=False).to(device)
    model = DDP(model, device_ids=[device])

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()

    step = 0
    for epoch in range(args.epochs):
        train_loader.sampler.set_epoch(epoch)
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            step += 1
            if step % args.save_interval_steps == 0 and rank == 0:
                save_checkpoint({
                    'step': step,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scaler_state_dict': scaler.state_dict()
                }, step, args.save_dir, args.s3_bucket, args.s3_prefix)
                print(f"[INFO] Checkpoint saved at step {step}")

        # Optional validation per epoch
        if rank == 0:
            validate(model, val_loader, device)

# ------------------ VALIDATION ------------------
def validate(model, val_loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(images)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    acc = correct / total
    print(f"[INFO] Validation Accuracy: {acc*100:.2f}%")

# ------------------ MAIN ------------------
if __name__ == "__main__":
    rank, world_size = setup_distributed()
    train(rank, world_size)
