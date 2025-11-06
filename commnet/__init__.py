"""
CommNet: Learning Multiagent Communication with Backpropagation

A modern PyTorch implementation of the CommNet paper.
"""

from .model import CommNet
from .trainer import CommNetTrainer

__version__ = "0.1.0"
__all__ = ["CommNet", "CommNetTrainer"]

