import os
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm

# CONFIG
TRAIN_CSV = r"C:\Users\likit\OneDrive\Documents\train1.xlsx"   # CSV: columns 'id', 'species'
TRAIN_IMAGES_DIR = r"C:\Users\likit\OneDrive\Documents\img1"
MODEL_PATH = "leaf_model.pth"
BATCH_SIZE = 32
EPOCHS = 10
IMG_SIZE = 224
LR = 1e-4

# DATASET
class PlantDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None):
        self.df = dataframe
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.df.iloc[idx]['id']
        label = self.df.iloc[idx]['species']
        img_path = os.path.join(self.img_dir, img_id)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

def main():
    # Load CSV
    df = pd.read_excel(TRAIN_CSV, dtype={'id': str})
    if not df['id'].iloc[0].lower().endswith(('.jpg', '.png', '.jpeg')):
        df['id'] = df['id'] + ".jpg"

    # Encode labels to integers
    label2idx = {label: idx for idx, label in enumerate(df['species'].unique())}
    df['species'] = df['species'].map(label2idx)
    num_classes = len(label2idx)

    # Train / Validation split
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['species'], random_state=42)

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Datasets & Loaders
    train_dataset = PlantDataset(train_df, TRAIN_IMAGES_DIR, transform=train_transform)
    val_dataset = PlantDataset(val_df, TRAIN_IMAGES_DIR, transform=val_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Model
    model = timm.create_model('mobilenetv2_100', pretrained=True, num_classes=num_classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # Training Loop
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
        val_acc = correct / len(val_dataset)
        print(f"Epoch [{epoch+1}/{EPOCHS}] Train Loss: {running_loss/len(train_loader):.4f} "
              f"Val Loss: {val_loss/len(val_loader):.4f} Val Acc: {val_acc:.4f}")

    # Save model checkpoint
    torch.save({
        'model_state_dict': model.state_dict(),
        'label2idx': label2idx
    }, MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
