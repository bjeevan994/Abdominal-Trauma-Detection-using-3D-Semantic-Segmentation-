# inference.py
import torch
import matplotlib.pyplot as plt
from models.unet3d import UNet3D
from utils.preprocessing import load_ct_scan, normalize_scan, to_tensor

def segment_ct(path):
    scan = normalize_scan(load_ct_scan(path))
    tensor = to_tensor(scan)
    model = UNet3D()
    model.eval()
    with torch.no_grad():
        output = model(tensor)
    mask = output.argmax(1).squeeze().numpy()
    return mask

def visualize_slice(scan, mask, slice_idx=50):
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.imshow(scan[:,:,slice_idx], cmap="gray")
    plt.title("CT Slice")
    plt.subplot(1,2,2)
    plt.imshow(mask[:,:,slice_idx], cmap="jet", alpha=0.5)
    plt.title("Segmentation")
    plt.show()
