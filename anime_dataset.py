"""
Clean Dataset Class for Anime Sketch Colorization
"""

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from pathlib import Path
import glob

class AnimeDataset(Dataset):
    """
    Clean dataset for anime sketch colorization
    
    Structure:
    dataset/
    ├── train/
    │   ├── sketches/    # Input sketch images
    │   └── colored/     # Target colored images
    └── test/
        ├── sketches/    # Test sketches
        └── colored/     # Ground truth (optional)
    """
    
    def __init__(self, data_dir: str, split: str = "train", image_size: int = 256):
        """
        Args:
            data_dir: Path to dataset directory
            split: "train", "val", or "test"
            image_size: Target image size
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.image_size = image_size
        
        # Get sketch files
        sketch_dir = self.data_dir / split / "sketches"
        self.sketch_files = sorted(list(sketch_dir.glob("*.png")) + list(sketch_dir.glob("*.jpg")))
        
        # Get colored files (if available)
        colored_dir = self.data_dir / split / "colored"
        if colored_dir.exists():
            self.colored_files = sorted(list(colored_dir.glob("*.png")) + list(colored_dir.glob("*.jpg")))
        else:
            self.colored_files = []
        
        print(f"📊 {split.upper()} Dataset:")
        print(f"   Sketches: {len(self.sketch_files)}")
        print(f"   Colored: {len(self.colored_files)}")
        
        if len(self.colored_files) > 0 and len(self.sketch_files) != len(self.colored_files):
            print("⚠️ Warning: Number of sketches and colored images don't match!")
    
    def __len__(self):
        return len(self.sketch_files)
    
    def __getitem__(self, idx):
        # Load sketch
        sketch_path = self.sketch_files[idx]
        sketch = Image.open(sketch_path).convert('RGB')
        sketch = sketch.resize((self.image_size, self.image_size))
        sketch = np.array(sketch, dtype=np.float32) / 255.0
        sketch = torch.tensor(sketch).permute(2, 0, 1)  # [C, H, W]
        
        # Load colored image (if available)
        if len(self.colored_files) > 0:
            colored_path = self.colored_files[idx]
            colored = Image.open(colored_path).convert('RGB')
            colored = colored.resize((self.image_size, self.image_size))
            colored = np.array(colored, dtype=np.float32) / 255.0
            colored = torch.tensor(colored).permute(2, 0, 1)  # [C, H, W]
            return sketch, colored
        else:
            return sketch, sketch_path.name  # Return filename for testing

def create_sample_data():
    """Create sample data from our existing test animation"""
    
    # Copy test animation to dataset
    import shutil
    
    # Train data (copy test animation as both sketch and colored)
    train_sketches = Path("dataset/train/sketches")
    train_colored = Path("dataset/train/colored")
    
    # Copy test animation files
    test_files = glob.glob("data/test_animation/*.png")
    for i, file_path in enumerate(test_files):
        # Copy as sketch
        shutil.copy(file_path, train_sketches / f"sketch_{i:03d}.png")
        # Copy as colored (we'll generate proper colored versions later)
        shutil.copy(file_path, train_colored / f"sketch_{i:03d}.png")
    
    # Test data
    test_sketches = Path("dataset/test/sketches")
    for i, file_path in enumerate(test_files[:2]):  # Use first 2 for testing
        shutil.copy(file_path, test_sketches / f"test_{i:03d}.png")
    
    print("✓ Created sample dataset from test animation")

if __name__ == "__main__":
    # Create sample data
    create_sample_data()
    
    # Test dataset loading
    dataset = AnimeDataset("dataset", "train")
    print(f"\n📈 Dataset ready! {len(dataset)} samples")
    
    # Test loading a sample
    sample = dataset[0]
    if isinstance(sample[1], torch.Tensor):
        print(f"✓ Sample shape - Sketch: {sample[0].shape}, Colored: {sample[1].shape}")
    else:
        print(f"✓ Sample shape - Sketch: {sample[0].shape}, Filename: {sample[1]}")