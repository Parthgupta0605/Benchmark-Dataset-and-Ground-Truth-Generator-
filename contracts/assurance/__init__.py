"""Optional contract assurance sidecar; core planning never imports this package.

Use ``session.wrap_planner(planner)`` and ``session.populate(...)``. Removing
those adapters restores the original path without changing contracts or registry.
"""
from .session import AssuranceError, AssuranceSession
from .checks import MethodRule

__all__ = ["AssuranceError", "AssuranceSession", "MethodRule"]
