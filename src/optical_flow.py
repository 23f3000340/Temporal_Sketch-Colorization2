"""
Stage 3: Optical Flow Computation
Track motion between consecutive frames
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple


class OpticalFlowTracker:
    """Compute optical flow between frames"""

    def __init__(self, method: str = 'farneback'):
        """Initialize optical flow tracker"""
        self.method = method
        self.pyr_scale = 0.5
        self.levels = 3
        self.winsize = 15
        self.iterations = 3
        self.poly_n = 5
        self.poly_sigma = 1.1

    def compute_flow(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray
    ) -> np.ndarray:
        """
        Compute dense optical flow
        Args:
            frame1: [H, W] grayscale or [H, W, 3] RGB
            frame2: [H, W] grayscale or [H, W, 3] RGB
        Returns:
            flow: [H, W, 2] float32 where flow[y,x] = [dx, dy]
        """
        if frame1.ndim == 3:
            frame1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2GRAY)
        if frame2.ndim == 3:
            frame2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            frame1, frame2, None,
            pyr_scale=self.pyr_scale,
            levels=self.levels,
            winsize=self.winsize,
            iterations=self.iterations,
            poly_n=self.poly_n,
            poly_sigma=self.poly_sigma,
            flags=0
        )
        return flow

    def compute_flow_magnitude(self, flow: np.ndarray) -> np.ndarray:
        """Compute flow magnitude"""
        magnitude = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
        return magnitude

    def compute_flow_confidence(self, flow: np.ndarray) -> np.ndarray:
        """Compute confidence based on flow magnitude"""
        magnitude = self.compute_flow_magnitude(flow)
        confidence = 1.0 / (1.0 + magnitude / 10.0)
        return confidence

    def visualize_flow(self, flow: np.ndarray, output_path: str):
        """Visualize optical flow"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        h, w = flow.shape[:2]
        mag, ang = cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1])
        hsv = np.zeros((h, w, 3), dtype=np.uint8)
        hsv[:, :, 0] = ang * 180 / np.pi / 2
        hsv[:, :, 1] = 255
        hsv[:, :, 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        cv2.imwrite(output_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        print(f"✓ Saved flow visualization: {output_path}")