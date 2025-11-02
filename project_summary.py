"""
Create a clear visualization of our results
"""

import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

def show_results():
    """Show input vs output comparison"""
    
    # Create figure
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Anime Sketch Colorization Results', fontsize=16)
    
    # Show test results
    for i in range(2):
        # Load input and output
        input_img = Image.open(f"results/test_output/test_{i:03d}_input.png")
        output_img = Image.open(f"results/test_output/test_{i:03d}_output.png")
        
        # Show input
        axes[i, 0].imshow(input_img)
        axes[i, 0].set_title(f"Input Sketch {i+1}")
        axes[i, 0].axis('off')
        
        # Show output
        axes[i, 1].imshow(output_img)
        axes[i, 1].set_title(f"Colorized Output {i+1}")
        axes[i, 1].axis('off')
        
        # Show comparison (side by side)
        combined = np.concatenate([np.array(input_img), np.array(output_img)], axis=1)
        axes[i, 2].imshow(combined)
        axes[i, 2].set_title(f"Input → Output {i+1}")
        axes[i, 2].axis('off')
        
        # Show previous diffusion result for comparison
        try:
            if i == 0:
                prev_result = Image.open("results/test_output/colored_0000.png")
            else:
                prev_result = Image.open("results/test_output/colored_0001.png")
            axes[i, 3].imshow(prev_result)
            axes[i, 3].set_title(f"Diffusion Result {i+1}")
            axes[i, 3].axis('off')
        except:
            axes[i, 3].text(0.5, 0.5, "No comparison\navailable", 
                          ha='center', va='center', transform=axes[i, 3].transAxes)
            axes[i, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig("results/comparison.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    print("✅ Comparison saved as results/comparison.png")

def print_summary():
    """Print project summary"""
    
    print("=" * 60)
    print("🎨 ANIME SKETCH COLORIZATION PROJECT SUMMARY")
    print("=" * 60)
    
    print("\n📊 DATASET STRUCTURE:")
    print("dataset/")
    print("├── train/sketches/    (5 training sketches)")
    print("├── train/colored/     (5 training targets)")
    print("└── test/sketches/     (2 test sketches)")
    
    print("\n🏗️ MODEL ARCHITECTURE:")
    print("- Simple CNN Encoder-Decoder")
    print("- Input: RGB sketch images (256x256)")
    print("- Output: RGB colored images (256x256)")
    print("- Training: MSE Loss, Adam optimizer")
    
    print("\n📈 TRAINING RESULTS:")
    print("- Epochs: 30")
    print("- Final Loss: 0.0670")
    print("- Device: MPS (Apple M2)")
    print("- Model saved: models/anime_colorizer_best.pth")
    
    print("\n🧪 TEST RESULTS:")
    print("- Test samples: 2")
    print("- Input sketches: results/test_output/test_*_input.png")
    print("- Colorized outputs: results/test_output/test_*_output.png")
    
    print("\n✅ WHAT WE ACHIEVED:")
    print("✓ Clean dataset organization")
    print("✓ Proper train/test split")
    print("✓ Working CNN model for sketch colorization")
    print("✓ Fast training on Mac M2 (MPS)")
    print("✓ Clear input/output visualization")
    
    print("\n🚀 NEXT STEPS:")
    print("1. Add more training data for better results")
    print("2. Implement temporal consistency for video")
    print("3. Fine-tune hyperparameters")
    print("4. Add data augmentation")
    
    print("=" * 60)

if __name__ == "__main__":
    print_summary()
    
    try:
        show_results()
    except Exception as e:
        print(f"Note: Could not create visualization: {e}")
        print("You can manually check the results in results/test_output/")