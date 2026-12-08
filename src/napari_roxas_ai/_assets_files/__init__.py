"""
The models and sample data, downloaded when missing (see the download
URL in the settings).

ex:
self._cells_model = AssetComboBox(CELLS_MODELS, label="Model:")
request_assets([SAMPLE_DATA], on_done=self._on_sample_data_ready)
if not ensure_file(CELLS_MODELS.directory / model_file): return
"""

from ._combo_box import DOWNLOAD_MENU_HINT, AssetComboBox
from ._manager import (
    assets_updated,
    update_assets,
    ensure_file,
    request_assets,
    wait_for_assets,
)
from ._registry import (
    ALL_ASSETS,
    CELLS_MODELS,
    DECAY_MODELS,
    DEFAULT_CELLS_MODEL,
    DEFAULT_DECAY_MODEL,
    DEFAULT_RINGS_MODEL,
    RINGS_MODELS,
    SAMPLE_DATA,
    Asset,
)

__all__ = [
    "ALL_ASSETS",
    "Asset",
    "AssetComboBox",
    "CELLS_MODELS",
    "DECAY_MODELS",
    "DEFAULT_CELLS_MODEL",
    "DEFAULT_DECAY_MODEL",
    "DEFAULT_RINGS_MODEL",
    "DOWNLOAD_MENU_HINT",
    "RINGS_MODELS",
    "SAMPLE_DATA",
    "assets_updated",
    "update_assets",
    "ensure_file",
    "request_assets",
    "wait_for_assets",
]
