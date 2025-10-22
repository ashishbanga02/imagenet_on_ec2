train_transformation = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_dataset = torchvision.datasets.ImageFolder(
    root=training_folder_name,
    transform=train_transformation
)
train_sampler = torch.utils.data.RandomSampler(train_dataset)
train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=30,
    sampler=train_sampler,
    num_workers = 4,
    pin_memory=True,
)

if __name__ == '__main__':
    for X, y in train_loader:
        break
    print(X.shape)
    show_image(X[0], y[0])






# ============================================================
# 🔄 2. Define transforms and DataLoader
# ============================================================



    dataset = datasets.ImageFolder(root=training_folder_name, transform=transform)
    loader = DataLoader(dataset, batch_size=64, num_workers=4, shuffle=False)

    mean = 0.
    std = 0.
    num_batches = 0

    for images, _ in tqdm(loader, desc="Computing mean & std"):
        # images shape: [B, 3, H, W]
        batch_mean = images.mean(dim=[0, 2, 3])
        batch_std = images.std(dim=[0, 2, 3])
        mean += batch_mean
        std += batch_std
        num_batches += 1

    mean /= num_batches
    std /= num_batches

    print(f"Mean: {mean}")
    print(f"Std: {std}")