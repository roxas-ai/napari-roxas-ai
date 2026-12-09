# Deep-Learning Segmentation Models

Technical reference on the deep-learning neural network architectures, boundary regression formulation, tiled inference pipeline, and model checkpoint management in **ROXAS AI**.

---

## Overview

Traditional quantitative wood anatomy (QWA) workflows often rely on manual thresholding and morphological filtering, which can be sensitive to staining variations, compression wood, cutting artifacts, or resin deposits. **ROXAS AI** replaces these manual thresholds with specialized deep-learning models trained specifically on conifer wood micro-sections and surface scans:

1. **Cell Lumina Semantic Segmentation (`linear_cells_conifers_v1.0.pt`)**: Delineates tracheid cell lumina across whole-slide cross-sections.
2. **Tree-Ring Boundary Regression (`linear_rings_conifers_v1.0.pt` / `linear_rings_angiosperms_v1.0.pt`)**: Detects annual growth boundaries using an iterative regression formulation along the radial axis, with one model for conifers (the default) and one for angiosperms.
3. **Decay Detection (`linear_decay_conifers_v1.0.pt`)**: Optional (**Use decay analysis**): detects decayed wood, and the cells touching it are left out of the cell segmentation.

All models run locally on your system using PyTorch and PyTorch Lightning. Inference seamlessly leverages hardware acceleration (NVIDIA CUDA or Apple Silicon Metal Performance Shaders / MPS) when available, falling back to multi-core CPU execution.

---

## Cell & Decay Models

The cell model and the decay model are self-contained `torch.package` bundles: the network, its pre-processing and its tiling are part of the bundle, not of the plugin. A new model only needs to follow this interface:

- **Bundle**: a `.pt` file created with `torch.package`, holding the pickled model as `<package>/model.pkl`.
- **`available_device`**: the plugin sets it to the device to run on (see *Hardware Acceleration* below). The model moves itself there.
- **`infer_steps(image)`**: a generator taking the RGB scan (`H × W × 3` NumPy array). It yields `(done, total)` after each processed part, which the plugin shows as progress, and returns an `H × W` array:
  - cell model: the cells (any nonzero value is a cell lumen);
  - decay model: the decayed areas (any nonzero value is decay).

The plugin then post-processes the result:

1. **Border Components**: cells touching the edge of the image are removed (`remove_border_touching_components`), so that no partial, truncated cell is measured.
2. **Decay** (with **Use decay analysis**): cells overlapping a decayed area by at least one pixel are removed (`remove_components_intersecting`).
3. The result is the `<sample>.cells` layer, a binary (0/1) mask.

---

## Tree-Ring Boundary Segmentation Model

Annual ring boundaries define the temporal framework for dendrochronological dating and ring-width series extraction.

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

### Iterative Boundary Regression Formulation

Unlike conventional semantic segmentation models that classify pixels independently (often leading to broken, fragmented, or bleeding ring lines), ROXAS AI adopts an **iterative regression formulation**:

- **Continuous Coordinate Trajectories**: The model regresses ordered coordinate trajectories $P_k = \{(y_1, x_1), (y_2, x_2), \dots, (y_n, x_n)\}$ representing each annual boundary line sequentially from the bark toward the pith.
- **Topological Continuity**: Because boundaries are represented as parametric curves, lines remain unbroken across faint latewood zones, narrow rings, or local staining blemishes.
- **Linear Conifer Adaptation**: While the generalized framework supports multi-species circular geometries (Katzenmaier et al. 2025), the integrated model checkpoint is optimized for linear radial microsections common in microtome-based quantitative wood anatomy.

### Post-Processing & Geometry Construction

Once boundary polyline trajectories are predicted:

1. **Left-to-Right Sorting**: Boundary point sequences are sorted from the left margin to the right margin (`rearrange_coordinates`).
2. **Horizontal Completion**: Boundary endpoints are extended horizontally to the image boundaries ($x = 0$ and $x = W - 1$) using `horizontal_rings_completion`, ensuring complete division into annual polygons without self-intersections.
3. **Dummy Top Boundary**: A horizontal reference line is prepended at $y = 0$ (row index `0`) to mark the outer, incomplete growth ring (assigned `enabled = False`).
4. **Rasterization & Ring Colormap**: The enclosed polygonal areas between consecutive boundaries are rasterized into integer labels, rendered using a high-contrast categorical ring colormap.

### Targeted Re-Segmentation Below a Given Year

In the **Edit Rings** widget (`6 - Edit rings`), users can re-run the deep-learning model starting from any selected calendar year. The model re-segments all boundaries below that anchor year while preserving manually validated boundaries above it, eliminating the need to re-process the entire image when correcting early-stage errors.

---

## Model Weights & Automatic Management

ROXAS AI automatically handles model checkpoint discovery, remote downloads, integrity checks, and local caching.

### Active Models (v0.2.2+)

| Target | Model File Name | Format | Description / Primary Task | Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Cell Segmentation** | `linear_cells_conifers_v1.0.pt` | PyTorch Package (`torch.package`) | Tracheid lumen semantic segmentation | Katzenmaier et al. (2023) |
| ↳ *Decay Detection* | `linear_decay_conifers_v1.0.pt` | PyTorch Package (`torch.package`) | Suppresses cells in decayed tissue (**Use decay analysis**) | — |
| **Ring Segmentation (Conifers)** | `linear_rings_conifers_v1.0.pt` | PyTorch Package (`torch.package`) | Annual ring boundary regression (default) | Katzenmaier et al. (in prep.) |
| **Ring Segmentation (Angiosperms)** | `linear_rings_angiosperms_v1.0.pt` | PyTorch Package (`torch.package`) | Annual ring boundary regression specialized for angiosperms | Katzenmaier et al. (in prep.) |

### Model Version History

The table below summarizes the evolution of all deep-learning models across plugin releases:

| Target | Model File Name | First Version | Latest Version | Notes / Lineage | Reference |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Cell Segmentation** | `linear_cells_model.pth` | v0.1.0 | v0.2.1 | Original raw PyTorch weights | Katzenmaier et al. (2023) |
| | `linear_cells_conifers_v1.0.pt` | v0.2.2 | Current | Migrated to self-contained `torch.package` bundle | Katzenmaier et al. (2023) |
| ↳ *Decay Detection* | `linear_decay_conifers_v1.0.pt` | v0.2.2 | Current | Suppresses cells in decayed tissue | — |
| **Ring Segmentation** | `linear_rings_model.pth` | v0.1.0 | v0.2.1 | Linear conifer rings; derived from circular angiosperm model | Katzenmaier et al. (2025) |
| | `LinearRingModel_v3_iterative.pt` | v0.2.0 | v0.2.1 | Linear conifer rings; adjusted to detect rings starting from manually edited ring | Katzenmaier et al. (2025) |
| | `linear_rings_conifers_v1.0.pt` | v0.2.2 | Current | Linear conifer rings (orig.: `LinearRingModel_Mask2Former_SwinT.pt`) | Katzenmaier et al. (in prep.) |
| | `linear_rings_angiosperms_v1.0.pt` | v0.2.2 | Current | Linear angiosperm rings (orig.: `LinearRingModel_Mask2Former_SwinT_Angiosperm.pt`) | Katzenmaier et al. (in prep.) |

### Background Download & Local Checkpoints

- **Automatic Asset Detection**: When a model dropdown is first shown (segmentation widgets, rings editor), ROXAS AI checks that the local directories (`_models/_cells`, `_models/_rings` and `_models/_decay`) contain every required model. The list of files per archive is kept in one place, `_assets_files/_registry.py`.
- **Download Location**: If checkpoints are missing or incomplete, the asset manager (`request_assets`) downloads `cells_models.zip`, `rings_models.zip` and `decay_models.zip` from the download URL in the settings (**Assets**), by default the Hugging Face repository `roxas-ai/napari-roxas-ai` (one branch per archive, one folder per plugin version). It can point to another server; `{version}` and `{archive}` in it are replaced by the plugin version and the archive name. A modal "Downloading assets" dialog shows the progress and can cancel the download. If the download fails or is cancelled, the model dropdowns stay empty and point to **File > IO Utilities > Download / Update ROXAS AI Assets**, which downloads every missing asset and updates those whose archive changed on the server (e.g. new models, or another download URL); open widgets list the models once it is done. The installed files always match the downloaded archive: files it no longer contains are removed, files added by the user are kept.
- **Model Versions**: Model files carry their version in their name, `<name>_v<version><ext>` (e.g. `linear_rings_conifers_v1.0.pt`); the plugin asks for `<name><ext>` and selects the matching file with the highest version. New versions (e.g. retrained weights) are delivered by updating the archive and must run with the same code; a model that needs other code gets another name.
- **Atomic Extraction & Tracking**: Archives are downloaded into temporary directories and only installed once complete. A `.asset_id` file records the installed archive (its ETag) and its files, so an unchanged archive is not downloaded again.
- **Offline Reliability**: Once downloaded, model checkpoints reside locally and do not require active internet access.

### Hardware Acceleration & Resource Management

- **Device Selection**: Controlled via the `processing.try_to_use_gpu` setting in `ZZ - Settings`.
  - **NVIDIA GPUs**: Leverages CUDA acceleration with tensor cores and mixed precision.
  - **Apple Silicon**: Uses Metal Performance Shaders (`mps`) backend on M-series chips.
  - **CPU Fallback**: Seamless fallback on systems without dedicated GPU hardware.
- **Thread Safety**: Multithreaded execution sets `torch.set_num_threads(1)` within background worker threads to prevent OpenMP runtime conflicts across Qt event loops.

---

## Scientific Literature & References

If you use ROXAS AI in academic publications, please cite the following foundational papers describing the deep-learning models:

- **Katzenmaier et al. (2023) — Conifer Cell Segmentation**:  
  Katzenmaier, M., Sainte Fare Garnot, V., Björklund, J., Schneider, L., Wegner, J. D., & von Arx, G. (2023). Towards ROXAS AI: deep learning for faster and more accurate conifer cell analysis. *Dendrochronologia*, 81, 126126.  
  [https://doi.org/10.1016/j.dendro.2023.126126](https://doi.org/10.1016/j.dendro.2023.126126)  
  *Introduces the deep-learning semantic segmentation framework for automated conifer tracheid lumen extraction and anatomical validation.*

- **Katzenmaier et al. (2025) — Tree-Ring Boundary Regression**:  
  Katzenmaier, M., Garnot, V. S. F., Wegner, J. D., & von Arx, G. (2025). Towards ROXAS AI: automatic multi-species ring boundaries segmentation as regression in anatomical images. *Frontiers in Plant Science*, 16, 1516635.  
  [https://doi.org/10.3389/fpls.2025.1516635](https://doi.org/10.3389/fpls.2025.1516635)  
  *Presents the iterative boundary regression formulation for tree-ring boundary detection in wood anatomical images.*

- **Katzenmaier et al. (in prep.) — Linear Ring Boundary Instance Segmentation**:  
  Katzenmaier, M., Garnot, V. S. F., Wegner, J. D., & von Arx, G. Deep learning instance segmentation delineates tree rings in quantitative wood anatomy images with expert-level accuracy. *(In preparation)*.  
  *Presents the Mask2Former-based instance segmentation models for linear conifer and angiosperm tree rings.*
