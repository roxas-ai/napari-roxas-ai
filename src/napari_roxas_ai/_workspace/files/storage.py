"""
Reading and writing a file's bytes, the same for every file of a sample
(what the bytes are is the file's own: see ``base.HeldFile``).
"""

import os
import tempfile
from pathlib import Path


def read_file(path: Path) -> bytes | None:
    """The bytes of ``path``; None without the file."""
    try:
        return Path(path).read_bytes()
    except FileNotFoundError:
        return None


def write_file(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` (its folder made if needed). The file is
    replaced whole: written next to it first, so that a failed write leaves
    the old file as it was."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
