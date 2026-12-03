"""Launch project modules inside a selected Python runtime without path shadowing.

This module intentionally uses only the standard library. The helper is run as
a file by external model environments; it resolves this project's namespaces
from the adjacent source or installed distribution while leaving third-party
imports to that Python environment.
"""

from __future__ import annotations

import os
import runpy
import sys
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder
from pathlib import Path
from typing import Iterable, Mapping


def isolated_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a child environment that cannot inherit another Python's paths."""
    result = dict(os.environ if env is None else env)
    result.pop("PYTHONPATH", None)
    result.pop("PYTHONHOME", None)
    result["PYTHONUTF8"] = "1"
    result["PYTHONIOENCODING"] = "utf-8:strict"
    return result


def runtime_command(python: str | os.PathLike[str], module: str,
                    args: Iterable[str] = ()) -> list[str]:
    """Build a command that loads a project module without changing sys.path."""
    entry = Path(__file__).resolve()
    return [str(python), str(entry), str(module), *(str(arg) for arg in args)]


def _run_project_module(module: str, args: list[str]) -> None:
    project_root = Path(__file__).resolve().parents[1]
    project_namespaces = {"video_transcribe", "services", "utils"}

    class ProjectFinder(MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] not in project_namespaces:
                return None
            search_path = [str(project_root)] if path is None else path
            return PathFinder.find_spec(fullname, search_path, target)

    sys.meta_path.insert(0, ProjectFinder())
    sys.argv = [module, *args]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


def main(argv: list[str] | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    if not values:
        raise SystemExit("runtime_entry requires a module name")
    _run_project_module(values[0], values[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
