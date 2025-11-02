"""
Clean Training Script for Anime Sketch Colorization
Using proper train/val/test split with AnimeDataset
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image
from tqdm import tqdm
import os
from pathlib import Path

from anime_dataset import AnimeDataset

class AnimeColorizer(nn.Module):
    """Simple but effective CNN for anime sketch colorization"""
    
    def __init__(self):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            # First block
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 256 -> 128
            
            # Second block
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 128 -> 64
            
            # Third block
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64 -> 32
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            # Upsample blocks
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 32 -> 64
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 64 -> 128
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),    # 128 -> 256
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Final layer
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

class AnimeTrainer:
    """Training class with proper train/val split"""
    
    def __init__(self, dataset_dir="dataset", device="mps", batch_size=4, lr=1e-4):
        self.device = device
        self.batch_size = batch_size
        
        # Create datasets
        self.train_dataset = AnimeDataset(dataset_dir, "train")
        
        # Try to create validation dataset
        try:
            self.val_dataset = AnimeDataset(dataset_dir, "val")
            self.has_val = len(self.val_dataset) > 0
        except:
            self.has_val = False
            print("ℹ️ No validation data found, using train data for validation")
        
        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset, 
            batch_size=batch_size, 
            shuffle=True,
            num_workers=0  # Mac compatibility
        )
        
        if self.has_val:
            self.val_loader = DataLoader(
                self.val_dataset, 
                batch_size=batch_size, 
                shuffle=False,
                num_workers=0
            )
        
        # Initialize model
        self.model = AnimeColorizer().to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        
        # Create models directory
        Path("models").mkdir(exist_ok=True)
        
        print(f"🚀 Trainer initialized:")
        print(f"   Device: {device}")
        print(f"   Train samples: {len(self.train_dataset)}")
        print(f"   Validation: {'Yes' if self.has_val else 'No'}")
        print(f"   Batch size: {batch_size}")
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        for batch_idx, (sketches, colored) in enumerate(self.train_loader):
            sketches = sketches.to(self.device)
            colored = colored.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(sketches)
            loss = self.criterion(outputs, colored)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)
    
    def validate(self):
        """Validation"""
        if not self.has_val:
            return 0.0
            
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for sketches, colored in self.val_loader:
                sketches = sketches.to(self.device)
                colored = colored.to(self.device)
                
                outputs = self.model(sketches)
                loss = self.criterion(outputs, colored)
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def train(self, num_epochs=50):
        """Full training loop"""
        best_val_loss = float('inf')
        
        print(f"\n🎯 Starting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss = self.validate() if self.has_val else train_loss
            
            # Print progress
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Val Loss: {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), "models/anime_colorizer_best.pth")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                torch.save(self.model.state_dict(), f"models/anime_colorizer_epoch_{epoch+1}.pth")
        
        print(f"✅ Training completed! Best validation loss: {best_val_loss:.4f}")
    
    def test(self, output_dir="results/test_output"):
        """Test on test dataset"""
        # Load best model
        self.model.load_state_dict(torch.load("models/anime_colorizer_best.pth"))
        self.model.eval()
        
        # Create test dataset
        test_dataset = AnimeDataset("dataset", "test")
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        print(f"🧪 Testing on {len(test_dataset)} samples...")
        
        with torch.no_grad():
            for i, (sketch, filename) in enumerate(test_loader):
                sketch = sketch.to(self.device)
                
                # Generate colored image
                output = self.model(sketch)
                
                # Convert to PIL and save
                output_np = output.squeeze().permute(1, 2, 0).cpu().numpy()
                output_np = (output_np * 255).astype(np.uint8)
                output_img = Image.fromarray(output_np)
                
                # Save both input and output
                sketch_np = sketch.squeeze().permute(1, 2, 0).cpu().numpy()
                sketch_np = (sketch_np * 255).astype(np.uint8)
                sketch_img = Image.fromarray(sketch_np)
                
                base_name = filename[0].split('.')[0] if isinstance(filename, tuple) else f"test_{i:03d}"
                
                sketch_img.save(f"{output_dir}/{base_name}_input.png")
                output_img.save(f"{output_dir}/{base_name}_output.png")
        
        print(f"✅ Test results saved to {output_dir}")

if __name__ == "__main__":
    # Train the model
    trainer = AnimeTrainer(device="mps", batch_size=2, lr=1e-4)
    trainer.train(num_epochs=30)
    
    # Test the model
    trainer.test()