"""
Test sketch preprocessing module
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import numpy as np
import cv2
from sketch_preprocessing import SketchPreprocessor


def test_preprocessing():
    """Test preprocessing"""
    preprocessor = SketchPreprocessor()
    img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    binary = preprocessor.preprocess(img)

    assert binary.shape == (512, 512)
    assert binary.dtype == np.uint8
    print("✓ Preprocessing test passed")


def test_contours():
    """Test contour extraction"""
    preprocessor = SketchPreprocessor()
    binary = np.zeros((256, 256), dtype=np.uint8)
    cv2.rectangle(binary, (50, 50), (150, 150), 255, 2)
    contours = preprocessor.extract_contours(binary)

    assert len(contours) > 0
    print("✓ Contour extraction test passed")


if __name__ == "__main__":
    test_preprocessing()
    test_contours()
    print("\n✓ All tests passed!")