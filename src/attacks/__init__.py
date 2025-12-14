"""
Adversarial attack implementations.
"""

from src.attacks.classical import ClassicalAttacker
from src.attacks.diffusion import DiffusionAttacker
from src.attacks.p2p import P2PAttacker

__all__ = ["ClassicalAttacker", "DiffusionAttacker", "P2PAttacker"]
