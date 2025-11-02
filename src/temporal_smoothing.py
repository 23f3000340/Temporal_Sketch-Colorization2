"""
Stage 7: Temporal Smoothing
Enforce temporal consistency across frames
"""

import cv2
import numpy as np
from typing import List


class TemporalSmoother:
    """Smooth frame sequence for temporal coherence"""

    def __init__(self):
        """Initialize smoother"""
        self.temporal_blend = 0.3

    def smooth_sequence(
        self,
        colored_frames: List[np.ndarray],
        flows: List[np.ndarray] = None
    ) -> List[np.ndarray]:
        """Smooth frame sequence"""
        if not colored_frames:
            return []

        smoothed = [colored_frames[0]]
        for i in range(1, len(colored_frames)):
            current = colored_frames[i].astype(np.float32) / 255.0
            previous = smoothed[-1].astype(np.float32) / 255.0

            if flows and i-1 < len(flows):
                flow = flows[i-1]
                warped_prev = self._warp_frame(previous, flow)
                smoothed_frame = (
                    self.temporal_blend * warped_prev +
                    (1 - self.temporal_blend) * current
                )
            else:
                smoothed_frame = (
                    self.temporal_blend * previous +
                    (1 - self.temporal_blend) * current
                )

            smoothed_frame = self._bilateral_smooth(smoothed_frame)
            smoothed_frame = (smoothed_frame * 255).astype(np.uint8)
            smoothed.append(smoothed_frame)

        return smoothed

    def _warp_frame(self, frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """Warp frame along optical flow"""
        h, w = frame.shape[:2]
        y, x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        x_warped = x + flow[:, :, 0]
        y_warped = y + flow[:, :, 1]

        x_warped = np.clip(x_warped, 0, w - 1).astype(np.float32)
        y_warped = np.clip(y_warped, 0, h - 1).astype(np.float32)

        warped = cv2.remap(frame, x_warped, y_warped,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return warped

    def _bilateral_smooth(self, frame: np.ndarray) -> np.ndarray:
        """Apply bilateral filtering"""
        frame_uint8 = (frame * 255).astype(np.uint8)
        smoothed = cv2.bilateralFilter(frame_uint8, d=9, sigmaColor=75, sigmaSpace=75)
        return smoothed.astype(np.float32) / 255.0