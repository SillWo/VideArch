"""Standalone terminology postcorrection pilot utilities."""

from .core import apply_decisions, generate_candidates
from .evaluation import evaluate

__all__ = ["apply_decisions", "evaluate", "generate_candidates"]
