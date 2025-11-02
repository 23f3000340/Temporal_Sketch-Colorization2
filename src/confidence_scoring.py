"""
Stage 8: Confidence Scoring
Compute quality metrics for each frame
"""

import numpy as np
from typing import Dict


class ConfidenceScorer:
    """Compute multi-source confidence scores"""

    def __init__(self):
        """Initialize scorer"""
        self.w_mesh = 0.25
        self.w_flow = 0.25
        self.w_temporal = 0.4

    def compute_frame_confidence(
        self,
        mesh,
        flow: np.ndarray = None,
        temporal_consistency: np.ndarray = None
    ) -> float:
        """Compute overall confidence"""
        confidences = []
        weights = []

        if mesh is not None and mesh.qualities is not None:
            mesh_conf = np.mean(mesh.qualities)
            confidences.append(mesh_conf)
            weights.append(self.w_mesh)

        if flow is not None:
            magnitude = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
            flow_conf = 1.0 / (1.0 + np.mean(magnitude) / 10.0)
            confidences.append(flow_conf)
            weights.append(self.w_flow)

        if temporal_consistency is not None:
            temporal_conf = np.mean(temporal_consistency)
            confidences.append(temporal_conf)
            weights.append(self.w_temporal)

        if confidences:
            weights = np.array(weights) / sum(weights)
            overall_conf = np.sum(np.array(confidences) * weights)
        else:
            overall_conf = 0.5

        return float(np.clip(overall_conf, 0, 1))

    def generate_report(self, frame_scores: Dict[int, float]) -> Dict:
        """Generate report"""
        scores = list(frame_scores.values())
        if not scores:
            return {}

        scores = np.array(scores)
        threshold_low = 0.5
        threshold_med = 0.7

        high_priority = [idx for idx, score in frame_scores.items() if score < threshold_low]
        med_priority = [idx for idx, score in frame_scores.items() if threshold_low <= score < threshold_med]

        return {
            'total_frames': len(scores),
            'avg_confidence': float(np.mean(scores)),
            'min_confidence': float(np.min(scores)),
            'max_confidence': float(np.max(scores)),
            'std_confidence': float(np.std(scores)),
            'high_priority_frames': high_priority,
            'medium_priority_frames': med_priority,
            'quality': self._assess_quality(np.mean(scores))
        }

    def _assess_quality(self, mean_conf: float) -> str:
        """Assess quality"""
        if mean_conf >= 0.8:
            return "Excellent"
        elif mean_conf >= 0.7:
            return "Good"
        elif mean_conf >= 0.6:
            return "Fair"
        else:
            return "Poor"