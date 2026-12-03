"""Lazy model stage API. Importing this package never loads model runtimes."""

from .registry import StageUnavailable, list_profiles, run_stage

__all__ = ["StageUnavailable", "list_profiles", "run_stage"]
