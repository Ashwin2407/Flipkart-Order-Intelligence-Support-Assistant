import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import datasets, transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    # 1. Transforms (Resizing to 112x112 speeds up CPU processing drastically)
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 2. Download and Split Data
    print("Loading Fashion-MNIST dataset...")
    raw_train = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

    # NumPy 2.0 compatible extraction
    targets = raw_train.targets.numpy()
    train_idx, val_idx = train_test_split(
        np.arange(len(targets)), test_size=5000, stratify=targets, random_state=42
    )

    train_subset = Subset(raw_train, train_idx)
    val_subset = Subset(raw_train, val_idx)

    # CRITICAL WINDOWS FIX: num_workers=0 prevents DataLoader process hangs
    train_loader = DataLoader(train_subset, batch_size=128, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=128, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)

    print(f"Dataset Splits -> Train: {len(train_subset)} | Val: {len(val_subset)} | Test: {len(test_dataset)}")

    # 3. Setup Pretrained Backbone (ResNet-18)
    weights = models.ResNet18_Weights.DEFAULT
    backbone = models.resnet18(weights=weights)
    feature_extractor = nn.Sequential(*list(backbone.children())[:-1]).to(device)
    feature_extractor.eval()

    # 4. Feature Caching with Progress Indicator
    def extract_and_cache(loader, name="Dataset"):
        feats_list, labels_list = [], []
        total_batches = len(loader)
        print(f"Extracting features for {name} ({total_batches} batches)...")
        with torch.no_grad():
            for i, (imgs, labels) in enumerate(loader, 1):
                imgs = imgs.to(device)
                feats = feature_extractor(imgs).squeeze(-1).squeeze(-1)
                feats_list.append(feats.cpu())
                labels_list.append(labels)
                if i % 50 == 0 or i == total_batches:
                    print(f"  Processed {i}/{total_batches} batches")
        return torch.cat(feats_list), torch.cat(labels_list)

    X_train_c, y_train_c = extract_and_cache(train_loader, "Train Split")
    X_val_c, y_val_c = extract_and_cache(val_loader, "Validation Split")
    X_test_c, y_test_c = extract_and_cache(test_loader, "Test Split")

    cached_train_loader = DataLoader(TensorDataset(X_train_c, y_train_c), batch_size=128, shuffle=True)
    cached_val_loader = DataLoader(TensorDataset(X_val_c, y_val_c), batch_size=128, shuffle=False)
    cached_test_loader = DataLoader(TensorDataset(X_test_c, y_test_c), batch_size=128, shuffle=False)

    # 5. Train Classifier Head
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(512, 10)
        def forward(self, x):
            return self.fc(x)

    head = Head().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(head.parameters(), lr=1e-3)

    print("\n--- Training Classifier Head ---")
    for epoch in range(1, 6):
        head.train()
        for feats, labels in cached_train_loader:
            feats, labels = feats.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(head(feats), labels)
            loss.backward()
            optimizer.step()

        head.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for feats, labels in cached_val_loader:
                feats = feats.to(device)
                preds = torch.argmax(head(feats), dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(labels.numpy())

        val_acc = accuracy_score(val_targets, val_preds)
        print(f"Epoch {epoch}/5 | Val Accuracy: {val_acc * 100:.2f}%")

    # 6. Build Final Model Assembly & Evaluate Test Set
    full_model = models.resnet18(weights=None)
    full_model.fc = nn.Linear(full_model.fc.in_features, 10)
    full_model.fc.load_state_dict(head.fc.state_dict())
    full_model.to(device)

    head.eval()
    test_preds, test_targets = [], []
    with torch.no_grad():
        for feats, labels in cached_test_loader:
            feats = feats.to(device)
            preds = torch.argmax(head(feats), dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(labels.numpy())

    test_acc = accuracy_score(test_targets, test_preds)
    print("\n==========================================")
    print(f"FINAL HELD-OUT TEST ACCURACY: {test_acc * 100:.2f}%")
    print("==========================================")

    print("\nPer-Class Classification Report:")
    print(classification_report(test_targets, test_preds, target_names=CLASS_NAMES, digits=4))

    print("\n10x10 Confusion Matrix:")
    print(confusion_matrix(test_targets, test_preds))

    # 7. Save Model Weights
    os.makedirs("models", exist_ok=True)
    torch.save(full_model.state_dict(), "models/product_classifier.pt")
    print("\nSaved model weights to 'models/product_classifier.pt'")

    # 8. Export Sample PNGs
    os.makedirs("data/sample_images", exist_ok=True)
    raw_test_untransformed = datasets.FashionMNIST(root="./data", train=False, download=True)

    sample_indices = [0, 1, 3, 6, 8]
    print("\nExporting sample PNG images...")
    for idx in sample_indices:
        img_pil, label_idx = raw_test_untransformed[idx]
        label_str = CLASS_NAMES[label_idx].lower().replace("/", "_").replace(" ", "_")
        filename = f"{idx:02d}_{label_str}.png"
        filepath = os.path.join("data/sample_images", filename)
        img_pil.save(filepath)
        print(f"Saved: {filepath}")

# Windows Entry Point Guard
if __name__ == "__main__":
    main()