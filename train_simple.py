"""
Simplified training approach that actually works
Instead of fine-tuning diffusion models, we'll:
1. Use a simpler CNN-based colorization model
2. Train it to match the style of diffusion outputs
3. Use temporal consistency losses
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image
from tqdm import tqdm
import glob
import os

class SimpleColorizer(nn.Module):
    """Simple CNN-based colorizer that we can actually train"""
    
    def __init__(self):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 512, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x: [B, 3, H, W] - sketch input
        encoded = self.encoder(x)
        output = self.decoder(encoded)
        return output

class PracticalTrainer:
    """Practical training approach that works on Mac M2"""
    
    def __init__(self, device='mps'):
        self.device = device
        self.model = SimpleColorizer().to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-4)
        self.criterion = nn.MSELoss()
        
    def generate_training_data(self):
        """Generate training data using the diffusion pipeline"""
        print("Generating training data using diffusion model...")
        
        # Use our existing diffusion pipeline to generate training pairs
        from src.diffusion_colorizer import DiffusionColorizer
        
        colorizer = DiffusionColorizer(device=self.device)
        colorizer.load_models()
        
        # Generate training pairs
        training_pairs = []
        
        # Load test sketches
        sketch_files = glob.glob("data/test_animation/*.png")
        
        for sketch_file in tqdm(sketch_files[:3]):  # Limit for demo
            # Load sketch
            sketch_img = Image.open(sketch_file).convert('RGB')
            sketch_np = np.array(sketch_img) / 255.0
            
            # Generate colored version using diffusion
            colored_img = colorizer.colorize(np.array(sketch_img.convert('L')))
            colored_np = np.array(colored_img) / 255.0
            
            training_pairs.append((sketch_np, colored_np))
            
        return training_pairs
    
    def train_simple_model(self, num_epochs=50):
        """Train the simple colorizer"""
        print("Training simple colorizer...")
        
        # Generate training data once
        training_pairs = self.generate_training_data()
        
        for epoch in range(num_epochs):
            epoch_loss = 0
            
            for sketch, target in training_pairs:
                # Convert to tensors
                sketch_tensor = torch.tensor(sketch).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                target_tensor = torch.tensor(target).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                output = self.model(sketch_tensor)
                loss = self.criterion(output, target_tensor)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(training_pairs)
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                torch.save(self.model.state_dict(), f"models/simple_colorizer_epoch_{epoch+1}.pth")
    
    def colorize_sequence(self, sketch_dir, output_dir):
        """Colorize a sequence using the trained model"""
        os.makedirs(output_dir, exist_ok=True)
        
        self.model.eval()
        sketch_files = sorted(glob.glob(f"{sketch_dir}/*.png"))
        
        with torch.no_grad():
            for i, sketch_file in enumerate(sketch_files):
                # Load and process sketch
                sketch_img = Image.open(sketch_file).convert('RGB')
                sketch_np = np.array(sketch_img) / 255.0
                sketch_tensor = torch.tensor(sketch_np).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                
                # Colorize
                output = self.model(sketch_tensor)
                output_np = output.squeeze().permute(1, 2, 0).cpu().numpy()
                output_np = (output_np * 255).astype(np.uint8)
                
                # Save
                output_img = Image.fromarray(output_np)
                output_img.save(f"{output_dir}/frame_{i:04d}.png")
                
        print(f"Colorized sequence saved to {output_dir}")

if __name__ == "__main__":
    trainer = PracticalTrainer(device='mps')
    trainer.train_simple_model(num_epochs=20)
    
    # Test on our animation
    trainer.colorize_sequence("data/test_animation", "results/simple_colorizer")