# Models & Assets

This page records how ROXAS AI loads and runs its deep-learning models, how their output is post-processed, and how model files and sample data are downloaded and tracked. It is the complete version: it repeats the model list from the user page and adds the interfaces and mechanisms. It describes the current behaviour of the code. What the models do and how to cite them is documented in [Segmentation Models](../reference/segmentation_models.md); how detection is run from the widgets in [Widgets & Groups](widgets_and_groups.md).

## Models

| Target | Model File Name | Format | Task | Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Cell Segmentation** | `linear_cells_conifers_v1.0.pt` | PyTorch Package (`torch.package`) | Tracheid lumen semantic segmentation | Katzenmaier et al. (2023) |
| ↳ *Decay Detection* | `linear_decay_conifers_v1.0.pt` | PyTorch Package (`torch.package`) | Suppresses cells in decayed tissue (**Use decay analysis**) | — |
| **Ring Segmentation (Conifers)** | `linear_rings_conifers_v1.0.pt` | PyTorch Package (`torch.package`) | Annual ring boundary regression (default) | Katzenmaier et al. (in prep.) |
| **Ring Segmentation (Angiosperms)** | `linear_rings_angiosperms_v1.0.pt` | PyTorch Package (`torch.package`) | Annual ring boundary regression specialized for angiosperms | Katzenmaier et al. (in prep.) |

All models run locally using PyTorch and PyTorch Lightning. The version history is kept on the user page ([Model Version History](../reference/segmentation_models.md#model-version-history)).

## Cell & Decay Models

The cell model and the decay model are self-contained `torch.package` bundles: the network, its pre-processing and its tiling are part of the bundle, not of the plugin. A new model only needs to follow this interface:

- **Bundle**: a `.pt` file created with `torch.package`, holding the pickled model as `<package>/model.pkl`.
- **`available_device`**: the plugin sets it to the device to run on (see [Hardware Acceleration](#hardware-acceleration-resource-management)). The model moves itself there.
- **`infer_steps(image)`**: a generator taking the RGB scan (`H × W × 3` NumPy array). It yields `(done, total)` after each processed part, which the plugin shows as progress, and returns an `H × W` array:
  - cell model: the cells (any nonzero value is a cell lumen);
  - decay model: the decayed areas (any nonzero value is decay).

The plugin then post-processes the result:

1. **Border Components**: cells touching the edge of the image are removed (`remove_border_touching_components`), so that no partial, truncated cell is measured.
2. **Decay** (with **Use decay analysis**): cells overlapping a decayed area by at least one pixel are removed (`remove_components_intersecting`).
3. The result is the `<sample>.cells` layer, a binary (0/1) mask.

## Tree-Ring Boundary Model

```
+-----------------------------------------------------------------------------+
|                           RING INFERENCE PIPELINE                           |
|                                                                             |
|  [ Full Scan Image / Radial Microsection ]                                  |
|         │                                                                   |
|         ▼                                                                   |
|  [ Iterative Boundary Regression Network (PackageImporter) ]                 |
|         │                                                                   |
|         ▼                                                                   |
|  [ Sequential Boundary Polylines (Bark -> Pith) ]                           |
|         │                                                                   |
|         ▼                                                                   |
|  [ Coordinate Reordering (Left-to-Right) ]                                  |
|         │                                                                   |
|         ▼                                                                   |
|  [ Horizontal Completion to Canvas Margins (x=0 to x=Width) ]                |
|         │                                                                   |
|         ▼                                                                   |
|  [ Top Incomplete Boundary Prepended (Dummy Row 0) ]                         |
|         │                                                                   |
|         ▼                                                                   |
|  [ Annual Ring Polygon Bands & Raster Labels (.rings) ]                     |
+-----------------------------------------------------------------------------+
```

The regression formulation itself is described on the user page ([Iterative Boundary Regression Formulation](../reference/segmentation_models.md#iterative-boundary-regression-formulation)).

### Post-Processing & Geometry Construction

Once boundary polyline trajectories are predicted:

1. **Left-to-Right Sorting**: boundary point sequences are sorted from the left margin to the right margin (`rearrange_coordinates`).
2. **Horizontal Completion**: boundary endpoints are extended horizontally to the image boundaries ($x = 0$ and $x = W - 1$) using `horizontal_rings_completion`, ensuring complete division into annual polygons without self-intersections. The same completion runs when ring edits are applied (see [Widgets & Groups → Ring Editing](widgets_and_groups.md)).
3. **Dummy Top Boundary**: a horizontal reference line is prepended at $y = 0$ (row index `0`) to mark the outer, incomplete growth ring (assigned `enabled = False`).
4. **Rasterization & Ring Colormap**: the enclosed polygonal areas between consecutive boundaries are rasterized into integer labels, rendered using a high-contrast categorical ring colormap (`rasterization` settings, see [Settings Schema](settings_schema.md)).

## Model Files & Automatic Management

ROXAS AI handles model discovery, downloads, integrity and local caching itself.

- **Automatic Asset Detection**: when a model dropdown is first shown (segmentation widgets, rings editor), ROXAS AI checks that the local directories (`_models/_cells`, `_models/_rings` and `_models/_decay`) contain every required model. The list of files per archive is kept in one place, `_assets_files/_registry.py`.
- **Download Location**: if checkpoints are missing or incomplete, the asset manager (`request_assets`) downloads `cells_models.zip`, `rings_models.zip` and `decay_models.zip` from the download URL in the settings (`assets.download_url`), by default the Hugging Face repository `roxas-ai/napari-roxas-ai` (one branch per archive, one folder per plugin version). It can point to another server; `{version}` and `{archive}` in it are replaced by the plugin version and the archive name. A modal "Downloading assets" dialog shows the progress and can cancel the download. If the download fails or is cancelled, the model dropdowns stay empty and point to **File > IO Utilities > Download / Update ROXAS AI Assets**, which downloads every missing asset and updates those whose archive changed on the server (e.g. new models, or another download URL); open widgets list the models once it is done. The installed files always match the downloaded archive: files it no longer contains are removed, files added by the user are kept.
- **Model Versions**: model files carry their version in their name, `<name>_v<version><ext>` (e.g. `linear_rings_conifers_v1.0.pt`); the plugin asks for `<name><ext>` and selects the matching file with the highest version. New versions (e.g. retrained weights) are delivered by updating the archive and must run with the same code; a model that needs other code gets another name.
- **Atomic Extraction & Tracking**: archives are downloaded into temporary directories and only installed once complete. A `.asset_id` file records the installed archive (its ETag) and its files, so an unchanged archive is not downloaded again.
- **Offline Reliability**: once downloaded, model checkpoints reside locally and do not require internet access.

## Hardware Acceleration & Resource Management

- **Device Selection**: controlled via the `processing.try_to_use_gpu` setting in **ZZ – Settings**.
  - **NVIDIA GPUs**: CUDA acceleration with tensor cores and mixed precision.
  - **Apple Silicon**: Metal Performance Shaders (`mps`) backend on M-series chips.
  - **CPU Fallback**: used on systems without a supported GPU.
- **Mixed precision**: `processing.try_to_use_autocast` is not read by the code. The cell and decay bundles decide this themselves once the device is set; the rings model uses mixed precision whenever it runs on a GPU that supports it (see [Settings Schema](settings_schema.md)).
- **Thread Safety**: background worker threads set `torch.set_num_threads(1)` to prevent OpenMP runtime conflicts across Qt event loops.
