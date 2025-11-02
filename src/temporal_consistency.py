"""
Stage 4: Temporal Correspondence Mapping
Map vertices between frames using optical flow
"""

import numpy as np
from scipy.spatial import KDTree
from typing import Tuple


class TemporalCorrespondence:
    """Map Delaunay vertices between frames"""

    def __init__(self, max_distance: float = 20.0):
        """Initialize temporal correspondence"""
        self.max_distance = max_distance

    def map_vertices(
        self,
        mesh_t,
        mesh_t1,
        flow: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Map Delaunay vertices from frame t to frame t+1
        Args:
            mesh_t: DelaunayMesh at time t
            mesh_t1: DelaunayMesh at time t+1
            flow: [H, W, 2] optical flow from t to t+1
        Returns:
            correspondences: [N] indices into mesh_t1.points
            confidences: [N] confidence scores in [0, 1]
        """
        # Warp vertices using optical flow
        warped_points = []
        for point in mesh_t.points:
            x, y = int(point[0]), int(point[1])
            if 0 <= y < flow.shape[0] and 0 <= x < flow.shape[1]:
                dx, dy = flow[y, x]
                warped = point + np.array([dx, dy])
            else:
                warped = point
            warped_points.append(warped)

        warped_points = np.array(warped_points, dtype=np.float32)

        # Find nearest neighbors
        tree = KDTree(mesh_t1.points)
        distances, indices = tree.query(warped_points, k=1)

        # Compute confidences
        correspondences = np.full(len(mesh_t.points), -1, dtype=np.int32)
        confidences = np.zeros(len(mesh_t.points), dtype=np.float32)

        for i, dist in enumerate(distances):
            if dist < self.max_distance:
                correspondences[i] = indices[i]
                confidences[i] = 1.0 / (1.0 + dist / 10.0)
            else:
                correspondences[i] = -1
                confidences[i] = 0.0

        return correspondences, confidences