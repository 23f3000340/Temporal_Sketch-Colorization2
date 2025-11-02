"""
Main Pipeline Orchestrator
Combines all stages into one workflow
"""

import numpy as np
import cv2
import torch
from pathlib import Path
from typing import List, Optional
import json
from tqdm import tqdm

from sketch_preprocessing import SketchPreprocessor
from delaunay_mesh import DelaunayMesh
from optical_flow import OpticalFlowTracker
from temporal_consistency import TemporalCorrespondence
from reference_encoder import ReferenceEncoder
from diffusion_colorizer import DiffusionColorizer
from temporal_smoothing import TemporalSmoother
from confidence_scoring import ConfidenceScorer
from utils import load_image, save_image, load_animation, create_video


class TemporalColorizationPipeline:
    """Complete temporal colorization pipeline"""

    def __init__(self, config=None):
        """Initialize pipeline"""
        self.config = config
        self.preprocessor = SketchPreprocessor()
        self.flow_tracker = OpticalFlowTracker()
        self.temporal_mapper = TemporalCorrespondence()
        self.ref_encoder = ReferenceEncoder()
        self.colorizer = DiffusionColorizer()
        self.smoother = TemporalSmoother()
        self.scorer = ConfidenceScorer()

        self.sketches = []
        self.meshes = []
        self.flows = []
        self.colored_frames = []
        self.smoothed_frames = []
        self.frame_scores = {}

    def process(
        self,
        animation_dir: str,
        reference_image_path: str,
        output_dir: str,
        num_frames: Optional[int] = None
    ):
        """Run complete pipeline"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "="*60)
        print("TEMPORAL SKETCH COLORIZATION PIPELINE")
        print("="*60)

        # Stage 1: Load
        print("\nStage 1: Loading Animation...")
        frames = load_animation(animation_dir, max_frames=num_frames)
        print(f"✓ Loaded {len(frames)} frames")
        ref_img = load_image(reference_image_path, color_mode='RGB')

        # Stage 2: Preprocess
        print("\nStage 2: Sketch Preprocessing...")
        for i, frame in enumerate(tqdm(frames)):
            sketch = self.preprocessor.preprocess(frame)
            self.sketches.append(sketch)

        # Stage 3: Delaunay
        print("\nStage 3: Delaunay Mesh...")
        for i, sketch in enumerate(tqdm(self.sketches)):
            contours = self.preprocessor.extract_contours(sketch)
            mesh = DelaunayMesh()
            mesh.build(contours, sketch.shape)
            self.meshes.append(mesh)

        # Stage 4: Optical Flow
        print("\nStage 4: Optical Flow...")
        for i in tqdm(range(len(self.sketches) - 1)):
            flow = self.flow_tracker.compute_flow(self.sketches[i], self.sketches[i+1])
            self.flows.append(flow)

        # Stage 5: Reference
        print("\nStage 5: Reference Encoding...")
        ref_colors = self.ref_encoder.extract_features(ref_img)
        prompt = "anime character colored with vivid colors, high quality"
        print(f"✓ Extracted color features")

        # Stage 6: Colorization
        print("\nStage 6: Diffusion Colorization...")
        self.colorizer.load_models()
        self.colored_frames = self.colorizer.batch_colorize(self.sketches, prompt=prompt)

        for i, colored in enumerate(self.colored_frames):
            save_image(f"{output_dir}/colored_{i:04d}.png", colored, color_mode='RGB')

        # Stage 7: Smoothing
        print("\nStage 7: Temporal Smoothing...")
        self.smoothed_frames = self.smoother.smooth_sequence(self.colored_frames, flows=self.flows)

        for i, smoothed in enumerate(self.smoothed_frames):
            save_image(f"{output_dir}/smoothed_{i:04d}.png", smoothed, color_mode='RGB')

        # Stage 8: Scoring
        print("\nStage 8: Confidence Scoring...")
        for i in range(len(self.colored_frames)):
            conf = self.scorer.compute_frame_confidence(self.meshes[i])
            self.frame_scores[i] = conf

        report = self.scorer.generate_report(self.frame_scores)

        # Save
        print("\nSaving Results...")
        with open(f"{output_dir}/frame_scores.json", 'w') as f:
            json.dump(self.frame_scores, f, indent=2)

        create_video(self.smoothed_frames, f"{output_dir}/output.mp4", fps=30)

        # Summary
        print("\n" + "="*60)
        print("PIPELINE COMPLETE!")
        print("="*60)
        print(f"Output: {output_dir}")
        print(f"Frames: {len(self.colored_frames)}")
        print(f"Avg Confidence: {report['avg_confidence']:.3f}")
        print(f"Quality: {report['quality']}")
        print("="*60)