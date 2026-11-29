import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import glob
import os

# A simple Fully Convolutional Network (No MaxPooling to avoid size mismatch errors)
class SimpleSegNet(nn.Module):
    def __init__(self):
        super(SimpleSegNet, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 1, 1)
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))

class BookDataset(Dataset):
    def __init__(self, img_paths, label_paths):
        self.img_paths = img_paths
        self.label_paths = label_paths
    def __len__(self):
        return len(self.img_paths)
    def __getitem__(self, idx):
        img = cv2.imread(self.img_paths[idx])
        img = cv2.resize(img, (256, 256)) # Smaller size for faster CPU training
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        
        label = cv2.imread(self.label_paths[idx], cv2.IMREAD_GRAYSCALE)
        label = cv2.resize(label, (256, 256))
        label = (label > 127).astype(np.float32)
        label = np.expand_dims(label, axis=0)
        
        return torch.tensor(img), torch.tensor(label)

print("Loading dataset...")
img_paths = sorted(glob.glob(r"C:\Users\saboor\measure-it\dataset\images\*.jpg"))
label_paths = sorted(glob.glob(r"C:\Users\saboor\measure-it\dataset\labels\*.png"))

print(f"Found {len(img_paths)} images and {len(label_paths)} labels.")

dataset = BookDataset(img_paths, label_paths)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True, drop_last=True)

device = torch.device("cpu")
model = SimpleSegNet().to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Starting training (3 epochs)...")
for epoch in range(3):
    epoch_loss = 0
    for imgs, labels in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    print(f"Epoch {epoch+1}/3, Loss: {epoch_loss/len(dataloader):.4f}")

os.makedirs("weights", exist_ok=True)
torch.save(model.state_dict(), "weights/unet.pth")
print("Model saved to models/weights/unet.pth")