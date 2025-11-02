"""
Stage 6: Diffusion-Based Colorization
Use Stable Diffusion to colorize sketches
"""

import os
import numpy as np
import torch
import cv2
from PIL import Image
from pathlib import Path
from typing import List, Optional
import gc

try:
    from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
except ImportError:
    print("Warning: diffusers not installed")


class DiffusionColorizer:
    """Diffusion-based sketch colorization"""

    def __init__(self, device: str = 'cuda'):
        """Initialize colorizer"""
        self.device = device
        self.pipe = None
        self.controlnet = None
        self.num_steps = 30
        self.guidance_scale = 7.5
        self.controlnet_scale = 1.0

    def load_models(self):
        """Load pre-trained diffusion models"""
        if self.pipe is not None:
            print("Models already loaded")
            return

        print("Loading diffusion models...")
        try:
            print(" - Loading ControlNet...")
            self.controlnet = ControlNetModel.from_pretrained(
                "lllyasviel/sd-controlnet-canny",
                torch_dtype=torch.float32
            )

            print(" - Loading Stable Diffusion...")
            self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                controlnet=self.controlnet,
                torch_dtype=torch.float32,
                safety_checker=None
            )
            self.pipe.to(self.device)
            self.pipe.enable_attention_slicing()

            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                print(" ✓ xformers enabled")
            except:
                print(" (xformers not available)")

            print("✓ Models loaded successfully\n")

        except Exception as e:
            print(f"Error loading models: {e}")
            raise

    def colorize(
        self,
        sketch: np.ndarray,
        prompt: str = "anime character colored with vivid colors",
        negative_prompt: str = "blurry, low quality",
        num_steps: Optional[int] = None
    ) -> np.ndarray:
        """Colorize a sketch frame"""
        if self.pipe is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")

        steps = num_steps or self.num_steps

        # Convert sketch
        if sketch.ndim == 2:
            sketch_rgb = cv2.cvtColor(sketch, cv2.COLOR_GRAY2RGB)
        else:
            sketch_rgb = sketch

        sketch_pil = Image.fromarray(sketch_rgb)

        # Run diffusion
        with torch.no_grad():
            output = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=sketch_pil,
                num_inference_steps=steps,
                guidance_scale=self.guidance_scale,
                controlnet_conditioning_scale=self.controlnet_scale
            )

        colored_pil = output.images[0]
        colored = np.array(colored_pil)

        if colored.dtype != np.uint8:
            colored = (colored * 255).astype(np.uint8)

        return colored

    def batch_colorize(
        self,
        sketches: List[np.ndarray],
        prompt: str = "anime character colored",
        show_progress: bool = True
    ) -> List[np.ndarray]:
        """Colorize multiple frames"""
        colored_frames = []
        iterator = sketches

        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(sketches, desc="Colorizing")
            except:
                pass

        for i, sketch in enumerate(iterator):
            try:
                colored = self.colorize(sketch, prompt=prompt)
                colored_frames.append(colored)
                torch.cuda.empty_cache()
                gc.collect()
            except Exception as e:
                print(f"Error frame {i}: {e}")
                colored_frames.append(np.zeros_like(sketch[:, :, :3], dtype=np.uint8))

        return colored_frames

    def set_parameters(self, num_steps: int = None, guidance_scale: float = None):
        """Set parameters"""
        if num_steps is not None:
            self.num_steps = num_steps
        if guidance_scale is not None:
            self.guidance_scale = guidance_scale