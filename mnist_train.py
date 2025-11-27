import os
import random
import zipfile
import shutil
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

DATASET_DIR = Path("data/ct_images")
KAGGLE_DATASET = "andrewmvd/ct-low-dose-reconstruction"
BATCH_SIZE = 8
IMG_SIZE = (128, 128)
NUM_EPOCHS = 8
LATENT_DIM = 256
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_image_file(filename):
    return filename.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]


def check_local_dataset():
    if DATASET_DIR.exists() and any(DATASET_DIR.glob("**/*")):
        image_files = [f for f in DATASET_DIR.glob("**/*") if is_image_file(f)]
        return len(image_files) > 0
    return False


class LocalImageDataset(Dataset):
    def __init__(self, folder, transform=None):
        self.folder = Path(folder)
        self.transform = transform
        self.files = [f for f in self.folder.glob("**/*") if f.is_file() and is_image_file(f)]
        if not self.files:
            raise RuntimeError(f"No image files found in {folder}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                if self.transform:
                    img = self.transform(img)
            return img, 0
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return torch.zeros(3, *IMG_SIZE), 0


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(True),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_enc = nn.Linear(256, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 256 * 8 * 8)

        self.decoder = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid()
        )

    def encode(self, x):
        z = self.encoder(x)
        z = self.global_pool(z).view(z.size(0), -1)
        return self.fc_enc(z)

    def decode(self, latent):
        z = self.fc_dec(latent)
        z = z.view(z.size(0), 256, 8, 8)
        return self.decoder(z)

    def forward(self, x):
        latent = self.encode(x)
        x_rec = self.decode(latent)
        return x_rec, latent


def download_kaggle_dataset(dataset_ref, out_dir):
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise RuntimeError("Install kaggle: pip install kaggle")

    api = KaggleApi()
    api.authenticate()
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading Kaggle dataset...")
    api.dataset_download_files(dataset_ref, path=str(out_dir), unzip=True)
    print("Download complete.")


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    for imgs, _ in tqdm(loader, desc="Training", leave=False):
        imgs = imgs.to(device)
        optimizer.zero_grad()
        rec, _ = model(imgs)
        loss = criterion(rec, imgs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
    return running_loss / len(loader.dataset)


def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for imgs, _ in tqdm(loader, desc="Validation", leave=False):
            imgs = imgs.to(device)
            rec, _ = model(imgs)
            loss = criterion(rec, imgs)
            running_loss += loss.item() * imgs.size(0)
    return running_loss / len(loader.dataset)


def main():
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor()
    ])

    if not check_local_dataset():
        print("No local images found. Downloading from Kaggle...")
        download_kaggle_dataset(KAGGLE_DATASET, DATASET_DIR)
    else:
        print("Using existing local dataset.")

    dataset = LocalImageDataset(DATASET_DIR, transform=transform)
    n = len(dataset)
    print(f"{n} images found.")

    train_size = int(0.8 * n)
    val_size = n - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = ConvAutoencoder(latent_dim=LATENT_DIM).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    for epoch in range(NUM_EPOCHS):
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss = validate_epoch(model, val_loader, criterion, DEVICE)

        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, LR: {optimizer.param_groups[0]['lr']:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'epoch': epoch
            }, "best_autoencoder.pth")
            print("Saved best model.")


if __name__ == "__main__":
    main()