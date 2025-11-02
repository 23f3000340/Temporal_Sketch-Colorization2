#!/usr/bin/env python3
"""
Improved training script with better data augmentation and model architecture
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

class ImprovedAnimeColorizer(nn.Module):
    """Improved U-Net style architecture with skip connections"""
    def __init__(self):
        super().__init__()
        
        # Encoder with more layers
        self.enc1 = self._conv_block(3, 64)
        self.enc2 = self._conv_block(64, 128)
        self.enc3 = self._conv_block(128, 256)
        self.enc4 = self._conv_block(256, 512)
        
        # Bottleneck
        self.bottleneck = self._conv_block(512, 1024)
        
        # Decoder with skip connections
        self.dec4 = self._upconv_block(1024, 512)
        self.dec3 = self._upconv_block(1024, 256)  # 512 + 512 from skip
        self.dec2 = self._upconv_block(512, 128)   # 256 + 256 from skip
        self.dec1 = self._upconv_block(256, 64)    # 128 + 128 from skip
        
        # Final layer
        self.final = nn.Sequential(
            nn.Conv2d(128, 3, 3, padding=1),  # 64 + 64 from skip
            nn.Tanh()
        )
        
        self.pool = nn.MaxPool2d(2, 2)
        
    def _conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def _upconv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder with skip connections
        e1 = self.enc1(x)
        e1_pool = self.pool(e1)
        
        e2 = self.enc2(e1_pool)
        e2_pool = self.pool(e2)
        
        e3 = self.enc3(e2_pool)
        e3_pool = self.pool(e3)
        
        e4 = self.enc4(e3_pool)
        e4_pool = self.pool(e4)
        
        # Bottleneck
        b = self.bottleneck(e4_pool)
        
        # Decoder with skip connections
        d4 = self.dec4(b)
        d4 = torch.cat([d4, e4], dim=1)
        
        d3 = self.dec3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        
        d2 = self.dec2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        
        d1 = self.dec1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        
        output = self.final(d1)
        return output

class AugmentedAnimeDataset:
    """Dataset with heavy augmentation to increase effective training data"""
    def __init__(self, data_dir, split="train"):
        self.data_dir = data_dir
        self.split = split
        
        # Enhanced augmentation pipeline
        self.augment_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self.simple_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Load file paths
        sketch_dir = os.path.join(data_dir, split, "sketches")
        colored_dir = os.path.join(data_dir, split, "colored")
        
        self.sketch_files = []
        self.colored_files = []
        
        if os.path.exists(sketch_dir) and os.path.exists(colored_dir):
            for filename in os.listdir(sketch_dir):
                if filename.endswith(('.png', '.jpg', '.jpeg')):
                    sketch_path = os.path.join(sketch_dir, filename)
                    # Look for corresponding colored image
                    colored_filename = filename.replace('test_', 'colored_test_')
                    colored_path = os.path.join(colored_dir, colored_filename)
                    
                    if os.path.exists(colored_path):
                        self.sketch_files.append(sketch_path)
                        self.colored_files.append(colored_path)
        
        print(f"Loaded {len(self.sketch_files)} {split} samples")
        
        # Create multiple augmented versions of each sample
        self.augmentation_factor = 10 if split == "train" else 1
    
    def __len__(self):
        return len(self.sketch_files) * self.augmentation_factor
    
    def __getitem__(self, idx):
        # Get base sample
        base_idx = idx // self.augmentation_factor
        
        sketch_path = self.sketch_files[base_idx]
        colored_path = self.colored_files[base_idx]
        
        # Load images
        sketch = Image.open(sketch_path).convert('RGB')
        colored = Image.open(colored_path).convert('RGB')
        
        # Apply same random transformation to both
        if self.split == "train":
            # Use augmentation for training
            seed = np.random.randint(2147483647)
            torch.manual_seed(seed)
            sketch_tensor = self.augment_transform(sketch)
            torch.manual_seed(seed)
            colored_tensor = self.augment_transform(colored)
        else:
            # Simple transform for validation
            sketch_tensor = self.simple_transform(sketch)
            colored_tensor = self.simple_transform(colored)
        
        return sketch_tensor, colored_tensor

def train_improved_model():
    """Train the improved colorization model"""
    print("🚀 Training Improved Anime Colorization Model")
    
    # Device setup
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create datasets with augmentation
    train_dataset = AugmentedAnimeDataset("dataset", "train")
    val_dataset = AugmentedAnimeDataset("dataset", "val")
    
    if len(train_dataset) == 0:
        print("❌ No training data found!")
        return
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Model setup
    model = ImprovedAnimeColorizer().to(device)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    
    # Training loop
    num_epochs = 200
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    print(f"\n🎯 Starting training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        
        for sketch_batch, colored_batch in train_pbar:
            sketch_batch = sketch_batch.to(device)
            colored_batch = colored_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(sketch_batch)
            loss = criterion(outputs, colored_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for sketch_batch, colored_batch in val_loader:
                sketch_batch = sketch_batch.to(device)
                colored_batch = colored_batch.to(device)
                outputs = model(sketch_batch)
                loss = criterion(outputs, colored_batch)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else avg_train_loss
        val_losses.append(avg_val_loss)
        
        # Learning rate scheduling
        scheduler.step()
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs("models", exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'loss': avg_val_loss,
                'train_loss': avg_train_loss
            }, "models/improved_anime_colorizer_best.pth")
            print(f"💾 Saved best model at epoch {epoch+1} with val_loss: {avg_val_loss:.4f}")
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        # Early stopping
        if epoch > 50 and avg_val_loss > best_val_loss * 1.1:
            print("Early stopping triggered!")
            break
    
    # Plot training curves
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Progress - Improved Model')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/improved_training_progress.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n🎉 Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved: models/improved_anime_colorizer_best.pth")

if __name__ == "__main__":
    train_improved_model()