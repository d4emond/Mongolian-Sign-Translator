"""Classical computer vision for hands: colour, background, contours and geometry.

frame -> segmentation (skin or glove mask) -> contours (palm, wrist, fingers) -> rig (21 estimated
points). Every step is fixed image processing and arithmetic. There is no trained model anywhere:
no neural network, no cascade, no fitted classifier.
"""

from .types import DetectedHead, HandGeometry, SegmentationSettings

__all__ = ["DetectedHead", "HandGeometry", "SegmentationSettings"]
