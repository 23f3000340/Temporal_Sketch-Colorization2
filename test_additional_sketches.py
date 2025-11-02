#!/usr/bin/env python3
"""
Test the additional sketches with the colorization model
"""

import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import os
from torchvision import transforms

class AnimeColorizer(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Tanh()
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

def load_model():
    """Load the trained colorization model"""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = AnimeColorizer().to(device)
    
    # Load the best model
    model_path = "models/anime_colorizer_best.pth"
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model.eval()
        print(f"✅ Loaded model: {model_path}")
        return model, device
    else:
        print(f"❌ Model not found: {model_path}")
        return None, device

def preprocess_image(image_path):
    """Preprocess image for the model"""
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    image = Image.open(image_path).convert('RGB')
    return transform(image).unsqueeze(0)

def postprocess_output(output_tensor):
    """Convert model output back to PIL Image"""
    # Denormalize
    output = (output_tensor.squeeze(0) + 1) / 2
    output = torch.clamp(output, 0, 1)
    
    # Convert to numpy
    output_np = output.permute(1, 2, 0).cpu().numpy()
    output_np = (output_np * 255).astype(np.uint8)
    
    return Image.fromarray(output_np)

def test_additional_sketches():
    """Test the additional sketches with the colorization model"""
    print("🎨 Testing additional sketches with colorization model...")
    
    # Load model
    model, device = load_model()
    if model is None:
        return
    
    # Input and output directories
    input_dir = "dataset/additional_sketches"
    output_dir = "dataset/additional_sketches/colorized"
    os.makedirs(output_dir, exist_ok=True)
    
    # Process each sketch
    sketch_files = [f for f in os.listdir(input_dir) if f.endswith('.png')]
    
    with torch.no_grad():
        for sketch_file in sketch_files:
            print(f"\nProcessing: {sketch_file}")
            
            try:
                # Load and preprocess
                input_path = os.path.join(input_dir, sketch_file)
                input_tensor = preprocess_image(input_path).to(device)
                
                # Generate colorized version
                output_tensor = model(input_tensor)
                
                # Postprocess and save
                colorized_image = postprocess_output(output_tensor)
                output_path = os.path.join(output_dir, f"colorized_{sketch_file}")
                colorized_image.save(output_path)
                
                print(f"  ✅ Saved: {output_path}")
                
            except Exception as e:
                print(f"  ❌ Error processing {sketch_file}: {e}")
    
    print(f"\n🎉 Colorization complete! Results saved in: {output_dir}")
    print("\nNow you can:")
    print("1. Upload the original sketches to your Streamlit dashboard")
    print("2. Compare with the model-generated colorized versions")
    print("3. Test the Live Colorization feature with these new sketches")

if __name__ == "__main__":
    test_additional_sketches()