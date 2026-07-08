# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from models.unet3d import UNet3D
from utils.metrics import iou_score

def train_model(train_loader, epochs=10):
    model = UNet3D()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        for scans, masks in train_loader:
            optimizer.zero_grad()
            outputs = model(scans)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, IoU: {iou_score(outputs.argmax(1), masks):.3f}")
