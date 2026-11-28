"""Solved Hearts spots for scoring a perfect-information network.

Each position has one player to move. That player can hold their score to a known
minimum. The other three play the card that leaves them with the most points, and
only then worry about their own score. A later checkpoint is measured by whether
its policy already picks that card and its value head already predicts the total.
"""

from benchmarks.evaluate import BenchmarkReport, evaluate_net
from benchmarks.positions import POSITIONS, BenchmarkPosition

__all__ = ["POSITIONS", "BenchmarkPosition", "BenchmarkReport", "evaluate_net"]
