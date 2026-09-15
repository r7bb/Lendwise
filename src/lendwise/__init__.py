"""Loan sanction amount estimation, as a reproducible pipeline.

Two stages. Stage 1 decides whether anything is sanctioned at all, stage 2
predicts how much for the applications it approves. The public surface is
kept small on purpose: everything downstream of training loads a TwoStageModel
and calls predict on it.
"""

from .config import load_config
from .model import Prediction, TwoStageModel

__all__ = ["load_config", "Prediction", "TwoStageModel"]
__version__ = "0.1.0"
