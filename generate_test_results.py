"""
Generate colored test results for the test dataset
"""

import torch
from PIL import Image
import numpy as np
from pathlib import Path
import glob
from train_clean import AnimeColorizer

def generate_test_results():
    """Generate colorized versions of test sketches"""
    
    print("🎨 Generating colorized test results...")
    
    # Load model
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AnimeColorizer().to(device)
    
    # Load best model (use only the simple model that matches our architecture)
    model_paths = [
        "models/anime_colorizer_best.pth"
    ]
    
    for model_path in model_paths:
        if Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # Full checkpoint with metadata
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ Loaded full checkpoint: {model_path}")
            else:
                # Direct state dict
                model.load_state_dict(checkpoint)
                print(f"✅ Loaded state dict: {model_path}")
            break
    
    model.eval()
    
    # Process test sketches
    test_sketches_dir = Path("dataset/test/sketches")
    test_colored_dir = Path("dataset/test/colored")
    test_colored_dir.mkdir(exist_ok=True)
    
    sketch_files = list(test_sketches_dir.glob("*.png"))
    print(f"Found {len(sketch_files)} test sketches")
    
    for i, sketch_file in enumerate(sketch_files):
        print(f"Processing {sketch_file.name}...")
        
        # Load sketch
        sketch_img = Image.open(sketch_file).convert('RGB')
        sketch_img = sketch_img.resize((256, 256))
        
        # Convert to tensor
        img_array = np.array(sketch_img, dtype=np.float32) / 255.0
        img_tensor = torch.tensor(img_array).permute(2, 0, 1).unsqueeze(0).to(device)
        
        # Colorize
        with torch.no_grad():
            output = model(img_tensor)
        
        # Convert back to PIL
        output_np = output.squeeze().permute(1, 2, 0).cpu().numpy()
        output_np = np.clip(output_np * 255, 0, 255).astype(np.uint8)
        colored_img = Image.fromarray(output_np)
        
        # Save colored result
        output_path = test_colored_dir / f"colored_{sketch_file.stem}.png"
        colored_img.save(output_path)
        print(f"  ✅ Saved: {output_path}")
    
    print(f"\n🎉 Generated {len(sketch_files)} colored test results!")
    print(f"📁 Results saved in: {test_colored_dir}")

if __name__ == "__main__":
    generate_test_results()