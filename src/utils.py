"""
Utility Functions
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple, Optional


def load_image(
    path: str,
    color_mode: str = 'RGB',
    target_size: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """
    Load image from file
    Args:
        path: Image file path
        color_mode: 'RGB', 'BGR', or 'GRAY'
        target_size: Optional (width, height) for resizing
    Returns:
        image: np.ndarray
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")

    # Convert color space
    if color_mode == 'RGB':
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif color_mode == 'GRAY':
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize if needed
    if target_size is not None:
        img = cv2.resize(img, target_size)

    return img


def save_image(
    path: str,
    image: np.ndarray,
    color_mode: str = 'RGB'
):
    """
    Save image to file
    Args:
        path: Output file path
        image: Image array
        color_mode: 'RGB', 'BGR', or 'GRAY'
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    # Convert color space
    if color_mode == 'RGB':
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    cv2.imwrite(path, image)


def load_animation(
    directory: str,
    max_frames: Optional[int] = None
) -> List[np.ndarray]:
    """
    Load all frames from directory
    Args:
        directory: Directory containing frame images
        max_frames: Limit number of frames
    Returns:
        frames: List of [H, W, 3] RGB images
    """
    frame_paths = sorted(Path(directory).glob("*.png"))
    if max_frames:
        frame_paths = frame_paths[:max_frames]

    frames = []
    for path in frame_paths:
        try:
            img = load_image(str(path), color_mode='RGB')
            frames.append(img)
        except Exception as e:
            print(f"Warning: Failed to load {path}: {e}")
            continue

    return frames


def save_animation(
    frames: List[np.ndarray],
    output_dir: str
):
    """Save frames to directory"""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        path = Path(output_dir) / f"frame_{i:04d}.png"
        save_image(str(path), frame, color_mode='RGB')


def create_video(
    frames: List[np.ndarray],
    output_path: str,
    fps: int = 30
):
    """
    Create video from frames
    Args:
        frames: List of [H, W, 3] frames (RGB)
        output_path: Output MP4 file path
        fps: Frames per second
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for frame in frames:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)

    writer.release()
    print(f"✓ Saved video: {output_path}")


def plot_image(
    image: np.ndarray,
    title: str = "",
    save_path: Optional[str] = None
):
    """Plot single image"""
    plt.figure(figsize=(8, 8))
    plt.imshow(image)
    plt.title(title)
    plt.axis('off')

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved: {save_path}")
    plt.close()


def plot_comparison(
    image1: np.ndarray,
    image2: np.ndarray,
    title1: str = "Image 1",
    title2: str = "Image 2",
    save_path: Optional[str] = None
):
    """Plot two images side-by-side"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(image1)
    axes[0].set_title(title1)
    axes[0].axis('off')

    axes[1].imshow(image2)
    axes[1].set_title(title2)
    axes[1].axis('off')

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved: {save_path}")
    plt.close()


def print_info(title: str, info: dict):
    """Print formatted information"""
    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}")
    for key, value in info.items():
        if isinstance(value, (int, float)):
            print(f" {key}: {value:.4f}" if isinstance(value, float) else f" {key}: {value}")
        else:
            print(f" {key}: {value}")
    print()