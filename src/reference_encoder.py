"""
Stage 5: Reference Image Encoding
Extract color features from reference images
"""

import cv2
import numpy as np
import pickle
from pathlib import Path
from sklearn.cluster import KMeans


class ReferenceEncoder:
    """Extract color features from reference images"""

    def __init__(self, num_colors: int = 10):
        """Initialize encoder"""
        self.num_colors = num_colors
        self.color_vocab = None

    def extract_features(self, image: np.ndarray) -> dict:
        """Extract color features from reference image"""
        # Resize
        image_resized = cv2.resize(image, (256, 256))

        # Convert to HSV
        if image_resized.ndim == 3 and image_resized.shape[2] == 3:
            hsv = cv2.cvtColor(image_resized, cv2.COLOR_RGB2HSV)
        else:
            hsv = image_resized

        # Compute histograms
        h_hist = cv2.calcHist([hsv], [0], None, [8], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256])
        v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256])

        h_hist = (h_hist / (h_hist.sum() + 1e-8)).flatten()
        s_hist = (s_hist / (s_hist.sum() + 1e-8)).flatten()
        v_hist = (v_hist / (v_hist.sum() + 1e-8)).flatten()

        histogram = np.concatenate([h_hist, s_hist, v_hist])

        # Extract dominant colors
        pixels = image_resized.reshape(-1, 3).astype(np.float32)
        kmeans = KMeans(n_clusters=self.num_colors, n_init=10, random_state=42)
        kmeans.fit(pixels)
        dominant_colors = kmeans.cluster_centers_.astype(np.uint8)
        color_weights = np.bincount(kmeans.labels_) / len(kmeans.labels_)

        self.color_vocab = {
            'colors': dominant_colors,
            'weights': color_weights,
            'histogram': histogram,
            'num_colors': self.num_colors
        }

        return self.color_vocab

    def save(self, path: str):
        """Save color vocabulary"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.color_vocab, f)
        print(f"✓ Saved color vocabulary: {path}")

    def load(self, path: str):
        """Load color vocabulary"""
        with open(path, 'rb') as f:
            self.color_vocab = pickle.load(f)
        print(f"✓ Loaded color vocabulary: {path}")