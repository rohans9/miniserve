"""Real-model tests need MLX; without it, do not even collect them.

These modules import `mlx` at the top, so collection fails before the `mlx` marker can
deselect them (CI has no MLX).
"""

import importlib.util

collect_ignore_glob = ["test_*.py"] if importlib.util.find_spec("mlx") is None else []
