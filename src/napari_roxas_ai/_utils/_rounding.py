"""Rounding the floats of nested data before it is written."""

from typing import Any

import numpy as np


def round_floats(obj: Any, decimals: int) -> Any:
    """A copy of ``obj`` (dicts, lists and tuples, any depth) with every
    float rounded to ``decimals``, so the file holds no IEEE 754 noise."""
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), decimals)
    if isinstance(obj, dict):
        return {k: round_floats(v, decimals) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        rounded = [round_floats(item, decimals) for item in obj]
        return tuple(rounded) if isinstance(obj, tuple) else rounded
    return obj
