# utils/preprocessing.py
import nibabel as nib
import numpy as np
import torch

def load_ct_scan(path):
    scan = nib.load(path)
    return scan.get_fdata()

def normalize_scan(scan):
    return (scan - np.mean(scan)) / np.std(scan)

def to_tensor(scan):
    return torch.tensor(scan, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
