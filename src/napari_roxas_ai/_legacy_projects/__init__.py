"""
Projects made by an older version of ROXAS AI: converted to today's files
when they are set as the project directory (see ``_operations``).
"""

from ._operations import (
    ConversionResult,
    LegacyNames,
    convert_project,
    convert_sample,
    samples_to_convert,
)


def convert_if_old(directory) -> None:
    """Convert the project ``directory`` if it was made by an older version
    (asks with a dialog)."""
    from ._dialog import convert_if_old as convert

    convert(directory)


__all__ = [
    "ConversionResult",
    "LegacyNames",
    "convert_if_old",
    "convert_project",
    "convert_sample",
    "samples_to_convert",
]
