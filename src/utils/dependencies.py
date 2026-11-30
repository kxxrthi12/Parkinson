"""Optional dependency helpers.

The project targets a full PyTorch research environment, but many modules can
still be imported in lightweight environments for documentation, dataset
analysis, API health checks, and tests.
"""

from __future__ import annotations

import importlib
from types import ModuleType


class MissingDependencyError(RuntimeError):
    """Raised when an optional dependency is required for a workflow."""


def optional_import(module_name: str) -> ModuleType | None:
    """Import a module if available, otherwise return None."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def require_dependency(module_name: str, purpose: str) -> ModuleType:
    """Import a dependency or raise a user-facing error."""
    module = optional_import(module_name)
    if module is None:
        raise MissingDependencyError(
            f"The '{module_name}' package is required for {purpose}. "
            "Install project dependencies with 'pip install -r requirements.txt'."
        )
    return module


def has_dependency(module_name: str) -> bool:
    """Return whether a dependency can be imported."""
    return optional_import(module_name) is not None
