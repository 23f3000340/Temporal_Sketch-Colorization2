"""
Stage 2: Delaunay Mesh Generation
Build Delaunay triangulation for geometric guidance
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from pathlib import Path
from typing import Tuple, List


class DelaunayMesh:
    """Build and analyze Delaunay triangulation"""

    def __init__(self):
        """Initialize mesh"""
        self.tri = None
        self.points = None
        self.qualities = None
        self.conf_map = None

    def build(
        self,
        contours: List[np.ndarray],
        image_shape: Tuple[int, int]
    ) -> 'DelaunayMesh':
        """
        Build Delaunay triangulation
        Args:
            contours: List of [N, 2] point arrays
            image_shape: (height, width)
        Returns:
            self (for method chaining)
        """
        h, w = image_shape

        # Extract points from contours
        contour_points = []
        for contour in contours:
            sampled = contour[::5]
            contour_points.extend(sampled)

        # Add grid points
        grid_y, grid_x = np.mgrid[0:h:32, 0:w:32]
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])

        # Add boundary points
        boundary = np.array([
            [0, 0], [w, 0], [w, h], [0, h],
            [w//2, 0], [0, h//2], [w, h//2], [w//2, h]
        ], dtype=np.float64)

        # Combine and deduplicate
        if contour_points:
            all_points = np.vstack([contour_points, grid_points, boundary])
        else:
            all_points = np.vstack([grid_points, boundary])

        self.points = np.unique(all_points.astype(np.float64), axis=0)

        if len(self.points) < 4:
            raise ValueError(f"Need at least 4 unique points, got {len(self.points)}")

        # Compute Delaunay
        self.tri = Delaunay(self.points)

        # Compute quality metrics
        self.qualities = self._compute_quality()

        # Create confidence map
        self.conf_map = self._create_confidence_map(image_shape)

        return self

    def _compute_quality(self) -> np.ndarray:
        """Compute triangle quality metrics"""
        qualities = []
        for simplex in self.tri.simplices:
            p1, p2, p3 = self.points[simplex]
            e1 = np.linalg.norm(p2 - p1)
            e2 = np.linalg.norm(p3 - p2)
            e3 = np.linalg.norm(p1 - p3)

            angles = []
            for a, b, c in [(e1, e3, e2), (e1, e2, e3), (e2, e3, e1)]:
                cos_angle = (a**2 + b**2 - c**2) / (2*a*b + 1e-8)
                angle = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi
                angles.append(angle)

            quality = min(angles) / 60.0
            quality = np.clip(quality, 0, 1)
            qualities.append(quality)

        return np.array(qualities)

    def _create_confidence_map(self, shape: Tuple[int, int]) -> np.ndarray:
        """Create per-pixel confidence map"""
        h, w = shape
        conf_map = np.zeros((h, w), dtype=np.float32)

        for idx, simplex in enumerate(self.tri.simplices):
            pts = self.points[simplex].astype(np.int32)
            cv2.fillConvexPoly(conf_map, pts, self.qualities[idx], lineType=cv2.LINE_AA)

        return conf_map

    def get_confidence_map(self) -> np.ndarray:
        """Get confidence map"""
        if self.conf_map is None:
            raise ValueError("Confidence map not computed. Call build() first.")

        return self.conf_map

    def visualize(self, output_path: str):
        """Visualize triangulation"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.triplot(
            self.points[:, 0], self.points[:, 1],
            self.tri.simplices, linewidth=0.5, color='black'
        )

        for idx, simplex in enumerate(self.tri.simplices):
            pts = self.points[simplex]
            ax.fill(
                pts[:, 0], pts[:, 1], alpha=0.3,
                color=plt.cm.RdYlGn(self.qualities[idx])
            )

        ax.scatter(self.points[:, 0], self.points[:, 1], s=5, c='red', alpha=0.5)
        ax.set_xlim(0, self.conf_map.shape[1])
        ax.set_ylim(0, self.conf_map.shape[0])
        ax.invert_yaxis()
        ax.set_aspect('equal')
        ax.set_title(f"Delaunay Mesh ({len(self.tri.simplices)} triangles)")

        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved mesh visualization: {output_path}")