"""
Clean Dataset Organization for Sketch Colorization
"""

import os
import shutil
from pathlib import Path
import glob

def organize_dataset():
    """Organize the dataset properly for training/validation/testing"""
    
    # Create clean dataset structure
    base_dir = Path("dataset")
    base_dir.mkdir(exist_ok=True)
    
    # Remove existing structure
    if base_dir.exists():
        shutil.rmtree(base_dir)
    
    # Create new structure
    (base_dir / "train" / "sketches").mkdir(parents=True, exist_ok=True)
    (base_dir / "train" / "colored").mkdir(parents=True, exist_ok=True)
    (base_dir / "val" / "sketches").mkdir(parents=True, exist_ok=True)
    (base_dir / "val" / "colored").mkdir(parents=True, exist_ok=True)
    (base_dir / "test" / "sketches").mkdir(parents=True, exist_ok=True)
    (base_dir / "test" / "colored").mkdir(parents=True, exist_ok=True)
    
    print("✓ Created clean dataset structure:")
    print("dataset/")
    print("├── train/")
    print("│   ├── sketches/")
    print("│   └── colored/")
    print("├── val/")
    print("│   ├── sketches/")
    print("│   └── colored/")
    print("└── test/")
    print("    ├── sketches/")
    print("    └── colored/")
    
    return base_dir

def cleanup_unnecessary_files():
    """Remove unnecessary files from the project"""
    
    files_to_remove = [
        "train_model.py",  # Failed diffusion fine-tuning
        "src/train.py",    # Failed diffusion fine-tuning
        "src/losses.py",   # Failed approach
        "test_colorizer.py", # Temporary test file
        "data/train/",     # Old data structure
        "data/val/",       # Old data structure
    ]
    
    for file_path in files_to_remove:
        path = Path(file_path)
        if path.exists():
            if path.is_file():
                path.unlink()
                print(f"✗ Removed: {file_path}")
            elif path.is_dir():
                shutil.rmtree(path)
                print(f"✗ Removed directory: {file_path}")

if __name__ == "__main__":
    print("🧹 Cleaning up project structure...")
    
    # Organize dataset
    dataset_dir = organize_dataset()
    
    # Cleanup unnecessary files
    cleanup_unnecessary_files()
    
    print("\n✅ Project cleaned up!")
    print("\nNext steps:")
    print("1. Put your sketch data in dataset/train/sketches/")
    print("2. Put corresponding colored images in dataset/train/colored/")
    print("3. Use train_simple.py to train the model")
    print("4. Test on dataset/test/sketches/")