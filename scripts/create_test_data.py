"""
Create simple test animation
"""

import os
import cv2
import numpy as np
from pathlib import Path


def create_test_animation(num_frames=5, output_dir="data/test_animation"):
    """Create simple test animation"""
    os.makedirs(output_dir, exist_ok=True)
    print("\nCreating test animation...")

    for frame_idx in range(num_frames):
        img = np.ones((256, 256, 3), dtype=np.uint8) * 255
        x = 50 + frame_idx * 30
        y = 100
        size = 50

        cv2.rectangle(img, (x, y), (x+size, y+size), (0, 0, 0), 2)
        output_path = Path(output_dir) / f"frame_{frame_idx:04d}.png"
        cv2.imwrite(str(output_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f" ✓ Created {output_path}")

    print(f"✓ Test animation created\n")


def create_reference_image(output_path="data/reference_images/ref.jpg"):
    """Create reference color image"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    ref_img = np.ones((256, 256, 3), dtype=np.uint8) * 255
    cv2.rectangle(ref_img, (50, 100), (100, 150), (0, 0, 255), -1)
    cv2.rectangle(ref_img, (100, 100), (150, 150), (0, 255, 0), -1)
    cv2.rectangle(ref_img, (150, 100), (200, 150), (255, 0, 0), -1)

    cv2.imwrite(output_path, cv2.cvtColor(ref_img, cv2.COLOR_RGB2BGR))
    print(f"✓ Created reference image: {output_path}\n")


if __name__ == "__main__":
    create_test_animation(num_frames=5)
    create_reference_image()
    print("✓ Test data created successfully!")