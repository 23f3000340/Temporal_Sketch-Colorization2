"""
Debug model structure and fix loading
"""

import torch
from pathlib import Path

def check_model_structure():
    """Check what's in the saved model files"""
    
    model_files = [
        "models/anime_colorizer_best.pth",
        "models/advanced_colorizer_best.pth"
    ]
    
    for model_file in model_files:
        if Path(model_file).exists():
            print(f"\n📁 Checking {model_file}:")
            
            try:
                checkpoint = torch.load(model_file, map_location="cpu")
                print(f"Type: {type(checkpoint)}")
                
                if isinstance(checkpoint, dict):
                    print("Keys:", list(checkpoint.keys()))
                    
                    if 'model_state_dict' in checkpoint:
                        print("Has model_state_dict - this is a full checkpoint")
                    else:
                        print("Direct state_dict")
                        
            except Exception as e:
                print(f"Error loading: {e}")

if __name__ == "__main__":
    check_model_structure()