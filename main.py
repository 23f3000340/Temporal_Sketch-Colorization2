#!/usr/bin/env python3
"""
Main entry point for Temporal Sketch Colorization Pipeline
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from pipeline import TemporalColorizationPipeline
from config import Config


def main():
    parser = argparse.ArgumentParser(
        description="Temporal Sketch Colorization Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Colorize test animation
    python main.py --input data/test_animation --reference data/reference_images/ref.jpg --output results/test_output

    # With custom parameters
    python main.py --input data/my_animation --reference data/ref.jpg --output results/output --steps 50

    # Fast mode (fewer steps)
    python main.py --input data/test_animation --reference data/reference_images/ref.jpg --output results/test_output --steps 20
    """
    )

    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Directory containing animation frames (PNG files)'
    )
    parser.add_argument(
        '--reference',
        type=str,
        required=True,
        help='Path to reference color image (JPG or PNG)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='results/output',
        help='Output directory for results (default: results/output)'
    )
    parser.add_argument(
        '--frames',
        type=int,
        default=None,
        help='Number of frames to process (default: all)'
    )
    parser.add_argument(
        '--steps',
        type=int,
        default=30,
        help='Diffusion steps (10-50, higher=better quality, default: 30)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to use (cuda or cpu, default: cuda)'
    )

    args = parser.parse_args()

    # Load config
    config = Config()

    # Create pipeline
    print("\n" + "="*60)
    print("TEMPORAL SKETCH COLORIZATION PIPELINE")
    print("="*60)
    print(f"Input: {args.input}")
    print(f"Reference: {args.reference}")
    print(f"Output: {args.output}")
    print(f"Steps: {args.steps}")
    print(f"Frames: {args.frames if args.frames else 'All'}")
    print(f"Device: {args.device}")
    print("="*60 + "\n")

    pipeline = TemporalColorizationPipeline(config)
    pipeline.colorizer.num_steps = args.steps
    pipeline.colorizer.device = args.device

    # Run pipeline
    try:
        pipeline.process(
            animation_dir=args.input,
            reference_image_path=args.reference,
            output_dir=args.output,
            num_frames=args.frames
        )
        print("\n✓ Pipeline completed successfully!")
    except FileNotFoundError as e:
        print(f"\n✗ Error: File not found - {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()