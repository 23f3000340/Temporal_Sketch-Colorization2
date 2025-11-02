"""
Dataset loader for sketch colorization training
"""

import os
from pathlib import Path
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class SketchDataset(Dataset):
    def __init__(self, data_dir: str):
        """
        Args:
            data_dir: Directory containing sketch sequences and reference images
        """
        self.data_dir = Path(data_dir)
        self.sketch_dirs = sorted([d for d in self.data_dir.glob("*/sketches")])
        self.ref_dirs = sorted([d for d in self.data_dir.glob("*/reference")])
        
    def __len__(self):
        return len(self.sketch_dirs)
    
    def __getitem__(self, idx):
        # Load sketch sequence
        sketch_dir = self.sketch_dirs[idx]
        sketch_paths = sorted(sketch_dir.glob("*.png"))
        
        # Only process first frame for now during development
        path = sketch_paths[0]
        img = Image.open(path).convert('RGB')  # Convert directly to RGB
        img = np.array(img, dtype=np.uint8)  # [H, W, 3]
        sketches = torch.tensor(img, dtype=torch.float32, requires_grad=True).permute(2, 0, 1) / 255.0  # [C, H, W]
        sketches = sketches.unsqueeze(0)  # [1, C, H, W]
        
        # Load reference image
        ref_dir = self.ref_dirs[idx]
        ref_path = next(ref_dir.glob("*.jpg"))
        ref_img = Image.open(ref_path).convert('RGB')
        ref_img = np.array(ref_img, dtype=np.float32) / 255.0
        reference = torch.tensor(ref_img, dtype=torch.float32).permute(2, 0, 1)  # [C, H, W]
        
        return sketches, reference