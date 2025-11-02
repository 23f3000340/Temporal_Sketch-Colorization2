"""
Stage 1: Sketch Preprocessing
Extract binary sketch from animation frames
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple


class SketchPreprocessor:
    """Extract clean sketch from animation frames"""

    def __init__(self, target_size: Tuple[int, int] = (512, 512)):
        """
        Initialize preprocessor
        Args:
            target_size: (width, height) for output sketch
        """
        self.target_size = target_size
        self.canny_low = 50
        self.canny_high = 150

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Convert image to binary sketch
        Process:
            1. Resize to target size
            2. Convert to grayscale
            3. Canny edge detection
            4. Invert (white lines on black)
            5. Morphological operations
        Args:
            image: [H, W, 3] RGB or [H, W] grayscale
        Returns:
            binary_sketch: [H, W] uint8, values in {0, 255}
        """
        if image is None:
            raise ValueError("Image is None")

        # 1. Resize
        if image.ndim == 3:
            h, w = image.shape[:2]
        else:
            h, w = image.shape

        if w != self.target_size[0] or h != self.target_size[1]:
            image = cv2.resize(image, self.target_size)

        # 2. Convert to grayscale
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # 3. Edge detection
        edges = cv2.Canny(gray, self.canny_low, self.canny_high)

        # 4. Invert
        binary = 255 - edges

        # 5. Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        return binary

    def extract_contours(self, binary: np.ndarray) -> List[np.ndarray]:
        """
        Extract contours from binary sketch
        Args:
            binary: [H, W] binary image
        Returns:
            contours: List of [N, 2] point arrays
        """
        # Invert the image to find contours (white objects on black background)
        inverted = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY_INV)[1]
        
        contours, _ = cv2.findContours(
            inverted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        simplified = []
        for contour in contours:
            epsilon = 0.01 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            if len(approx) > 3:  # Changed from 5 to 3 to detect simpler shapes
                simplified.append(approx.reshape(-1, 2))

        return simplified

    def batch_preprocess(self, frame_paths: List[Path]) -> List[np.ndarray]:
        """Process multiple frames"""
        sketches = []
        for path in frame_paths:
            try:
                img = cv2.imread(str(path))
                if img is None:
                    print(f"Warning: Failed to load {path}")
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                binary = self.preprocess(img)
                sketches.append(binary)
            except Exception as e:
                print(f"Error processing {path}: {e}")
                continue

        return sketches