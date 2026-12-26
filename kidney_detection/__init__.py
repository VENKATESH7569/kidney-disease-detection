"""Kidney disease detection — synthetic-data CNN rebuild.

Synthetic images only. No real patient data. Not a medical device.
"""

from .cnn import SimpleCNN
from .data import CLASSES, generate_dataset, generate_image, train_test_split

__version__ = "0.1.0"
__all__ = ["CLASSES", "SimpleCNN", "generate_dataset", "generate_image",
           "train_test_split", "__version__"]
