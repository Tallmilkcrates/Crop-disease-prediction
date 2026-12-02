import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "PlantVillage"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

SEED = 42
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-3
IMAGE_SIZE = 224
random.seed(SEED)
torch.manual_seed(SEED)

def main():
    if not DATA_DIR.exists() or not any(p.is_dir() for p in DATA_DIR.iterdir()):
        raise SystemExit(
            "Dataset folders not found. Put PlantVillage class folders inside "
            "'data/PlantVillage/'. See README.md."
        )

    train_tfms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tfms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # Use one dataset for class discovery, then separate transform views.
    base = datasets.ImageFolder(DATA_DIR)
    classes = base.classes
    if len(classes) < 2:
        raise SystemExit("Expected at least two class folders in the dataset.")

    n_val = max(1, int(0.2 * len(base)))
    n_train = len(base) - n_val
    train_subset, val_subset = random_split(
        range(len(base)), [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )
    train_ds = datasets.ImageFolder(DATA_DIR, transform=train_tfms)
    val_ds = datasets.ImageFolder(DATA_DIR, transform=eval_tfms)
    train_ds = torch.utils.data.Subset(train_ds, train_subset.indices)
    val_ds = torch.utils.data.Subset(val_ds, val_subset.indices)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Images: {len(base)} | Classes: {len(classes)}")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    best_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                predictions = model(images).argmax(1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / max(total, 1)
        avg_loss = train_loss / max(len(train_ds), 1)
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | train loss: {avg_loss:.4f} | val accuracy: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model_state": model.state_dict(), "classes": classes}, MODEL_DIR / "crop_disease_model.pth")
            with open(MODEL_DIR / "classes.json", "w", encoding="utf-8") as f:
                json.dump(classes, f, indent=2)

    print(f"Training complete. Best validation accuracy: {best_acc*100:.2f}%")
    print("Model saved in models/crop_disease_model.pth")

if __name__ == "__main__":
    main()
