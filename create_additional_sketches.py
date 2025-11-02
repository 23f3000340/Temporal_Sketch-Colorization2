#!/usr/bin/env python3
"""
Create additional test sketches for the colorization model
"""

import numpy as np
from PIL import Image, ImageDraw
import os

def create_anime_face_sketch():
    """Create a simple anime face sketch"""
    img = Image.new('RGB', (256, 256), 'white')
    draw = ImageDraw.Draw(img)
    
    # Face outline (oval)
    draw.ellipse([50, 40, 206, 220], outline='black', width=3)
    
    # Eyes
    # Left eye
    draw.ellipse([80, 100, 110, 130], outline='black', width=2)
    draw.ellipse([85, 105, 105, 125], fill='black')
    
    # Right eye  
    draw.ellipse([146, 100, 176, 130], outline='black', width=2)
    draw.ellipse([151, 105, 171, 125], fill='black')
    
    # Nose (small line)
    draw.line([128, 140, 128, 150], fill='black', width=2)
    
    # Mouth
    draw.arc([115, 160, 141, 180], 0, 180, fill='black', width=2)
    
    # Hair (spiky anime style)
    # Bangs
    draw.line([70, 60, 90, 40], fill='black', width=3)
    draw.line([90, 40, 110, 45], fill='black', width=3)
    draw.line([110, 45, 130, 35], fill='black', width=3)
    draw.line([130, 35, 150, 40], fill='black', width=3)
    draw.line([150, 40, 170, 45], fill='black', width=3)
    draw.line([170, 45, 186, 60], fill='black', width=3)
    
    return img

def create_cat_sketch():
    """Create a cute cat sketch"""
    img = Image.new('RGB', (256, 256), 'white')
    draw = ImageDraw.Draw(img)
    
    # Cat head (circle)
    draw.ellipse([80, 80, 176, 176], outline='black', width=3)
    
    # Ears
    draw.polygon([(90, 80), (110, 40), (130, 80)], outline='black', width=2)
    draw.polygon([(126, 80), (146, 40), (166, 80)], outline='black', width=2)
    
    # Eyes
    draw.ellipse([100, 110, 120, 130], outline='black', width=2)
    draw.ellipse([136, 110, 156, 130], outline='black', width=2)
    
    # Pupils
    draw.ellipse([105, 115, 115, 125], fill='black')
    draw.ellipse([141, 115, 151, 125], fill='black')
    
    # Nose (triangle)
    draw.polygon([(126, 135), (130, 145), (122, 145)], fill='black')
    
    # Mouth
    draw.arc([118, 145, 138, 160], 0, 180, fill='black', width=2)
    
    # Whiskers
    draw.line([90, 140, 110, 135], fill='black', width=2)
    draw.line([90, 150, 110, 150], fill='black', width=2)
    draw.line([146, 135, 166, 140], fill='black', width=2)
    draw.line([146, 150, 166, 150], fill='black', width=2)
    
    return img

def create_flower_sketch():
    """Create a simple flower sketch"""
    img = Image.new('RGB', (256, 256), 'white')
    draw = ImageDraw.Draw(img)
    
    # Stem
    draw.line([128, 220, 128, 140], fill='black', width=4)
    
    # Flower center
    draw.ellipse([118, 80, 138, 100], outline='black', width=2, fill='white')
    
    # Petals (5 petals around center)
    # Top petal
    draw.ellipse([118, 50, 138, 85], outline='black', width=2)
    # Top right
    draw.ellipse([135, 65, 155, 95], outline='black', width=2)
    # Bottom right
    draw.ellipse([135, 95, 155, 125], outline='black', width=2)
    # Bottom left
    draw.ellipse([101, 95, 121, 125], outline='black', width=2)
    # Top left
    draw.ellipse([101, 65, 121, 95], outline='black', width=2)
    
    # Leaves
    draw.ellipse([140, 160, 170, 190], outline='black', width=2)
    draw.ellipse([86, 160, 116, 190], outline='black', width=2)
    
    return img

def create_house_sketch():
    """Create a simple house sketch"""
    img = Image.new('RGB', (256, 256), 'white')
    draw = ImageDraw.Draw(img)
    
    # House base (rectangle)
    draw.rectangle([80, 140, 176, 220], outline='black', width=3)
    
    # Roof (triangle)
    draw.polygon([(70, 140), (128, 80), (186, 140)], outline='black', width=3)
    
    # Door
    draw.rectangle([110, 180, 140, 220], outline='black', width=2)
    draw.ellipse([135, 195, 140, 200], fill='black')  # Door handle
    
    # Windows
    draw.rectangle([90, 155, 110, 175], outline='black', width=2)
    draw.rectangle([146, 155, 166, 175], outline='black', width=2)
    
    # Window crosses
    draw.line([100, 155, 100, 175], fill='black', width=1)
    draw.line([90, 165, 110, 165], fill='black', width=1)
    draw.line([156, 155, 156, 175], fill='black', width=1)
    draw.line([146, 165, 166, 165], fill='black', width=1)
    
    # Chimney
    draw.rectangle([150, 90, 170, 120], outline='black', width=2)
    
    return img

def create_tree_sketch():
    """Create a simple tree sketch"""
    img = Image.new('RGB', (256, 256), 'white')
    draw = ImageDraw.Draw(img)
    
    # Trunk
    draw.rectangle([118, 160, 138, 220], outline='black', width=3)
    
    # Tree crown (circle with irregular edges)
    draw.ellipse([70, 60, 186, 176], outline='black', width=3)
    
    # Add some texture to the crown
    draw.arc([80, 70, 120, 110], 45, 225, fill='black', width=2)
    draw.arc([136, 70, 176, 110], 315, 135, fill='black', width=2)
    draw.arc([90, 120, 130, 160], 0, 180, fill='black', width=2)
    draw.arc([126, 120, 166, 160], 180, 360, fill='black', width=2)
    
    # Branches
    draw.line([128, 140, 110, 120], fill='black', width=2)
    draw.line([128, 150, 146, 130], fill='black', width=2)
    
    return img

def main():
    """Create additional test sketches"""
    print("🎨 Creating additional test sketches...")
    
    # Create additional sketches directory
    additional_dir = "dataset/additional_sketches"
    os.makedirs(additional_dir, exist_ok=True)
    
    # Create sketches
    sketches = {
        "anime_girl.png": create_anime_face_sketch,
        "cute_cat.png": create_cat_sketch,
        "simple_flower.png": create_flower_sketch,
        "cozy_house.png": create_house_sketch,
        "big_tree.png": create_tree_sketch
    }
    
    for filename, create_func in sketches.items():
        sketch = create_func()
        # Convert to grayscale for sketch effect
        sketch = sketch.convert('L').convert('RGB')
        
        filepath = os.path.join(additional_dir, filename)
        sketch.save(filepath)
        print(f"  ✅ Created: {filepath}")
    
    print(f"\n🎉 Created {len(sketches)} additional sketches in {additional_dir}/")
    print("\nYou can now:")
    print("1. Upload these to your Streamlit dashboard")
    print("2. Test them with your colorization model")
    print("3. Compare results with the existing test set")

if __name__ == "__main__":
    main()