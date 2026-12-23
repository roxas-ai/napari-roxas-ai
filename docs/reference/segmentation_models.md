# Deep-Learning Segmentation Models

The deep-learning models **ROXAS AI** uses to detect cells and tree-ring boundaries, what they do with your images, and how to cite them. Technical details (model interface, post-processing steps, downloads and file tracking): [In Depth → Models & Assets](../developer/models_and_assets.md).

---

## Overview

Traditional quantitative wood anatomy (QWA) workflows often rely on manual thresholding and morphological filtering, which can be sensitive to staining variations, compression wood, cutting artifacts, or resin deposits. **ROXAS AI** replaces these manual thresholds with specialized deep-learning models trained specifically on conifer wood micro-sections and surface scans:

1. **Cell Lumina Semantic Segmentation (`linear_cells_conifers_v1.0.pt`)**: Delineates tracheid cell lumina across whole-slide cross-sections.
2. **Tree-Ring Boundary Regression (`linear_rings_conifers_v1.0.pt` / `linear_rings_angiosperms_v1.0.pt`)**: Detects annual growth boundaries using an iterative regression formulation along the radial axis, with one model for conifers (the default) and one for angiosperms.
3. **Decay Detection (`linear_decay_conifers_v1.0.pt`)**: Optional (**Use decay analysis**): detects decayed wood, and the cells touching it are left out of the cell segmentation.

All models run locally on your computer. Detection uses a compatible graphics card (NVIDIA, Apple Silicon or Intel) when one is available and enabled in [Settings](../user_guide/settings.md#general), and otherwise runs on the processor.

---

## Cell & Decay Models

The cell model finds the lumina of the cells. Before the result is shown:

- **Cells touching the image edge are removed**, so that no partial, truncated cell is measured.
- **With Use decay analysis**, the decay model finds decayed wood, and cells overlapping it are removed.

The result is the `<sample>.cells` layer.

---

## Tree-Ring Boundary Segmentation Model

Annual ring boundaries define the temporal framework for dendrochronological dating and ring-width series extraction.

### Iterative Boundary Regression Formulation

Unlike conventional semantic segmentation models that classify pixels independently (often leading to broken, fragmented, or bleeding ring lines), ROXAS AI adopts an **iterative regression formulation**:

- **Continuous Coordinate Trajectories**: The model regresses ordered coordinate trajectories $P_k = \{(y_1, x_1), (y_2, x_2), \dots, (y_n, x_n)\}$ representing each annual boundary line sequentially from the bark toward the pith.
- **Topological Continuity**: Because boundaries are represented as parametric curves, lines remain unbroken across faint latewood zones, narrow rings, or local staining blemishes.
- **Linear Conifer Adaptation**: While the generalized framework supports multi-species circular geometries (Katzenmaier et al. 2025), the integrated model checkpoint is optimized for linear radial microsections common in microtome-based quantitative wood anatomy.

### From Boundaries to Rings

After detection:

- Each boundary is extended to the left and right image edges with a straight horizontal line where it stops short of them.
- The area above the first boundary is the outermost, incomplete ring; it is shown in its own colour.
- The areas between consecutive boundaries become the annual rings of the `<sample>.rings` layer, numbered back from the outermost complete year.

---

## Models

### Active Models (v0.2.2+)

| Target | Model File Name | Description / Primary Task | Reference / Author |
| :--- | :--- | :--- | :--- |
| **Cell Segmentation** | `linear_cells_conifers_v1.0.pt` | Tracheid lumen semantic segmentation | Luca Zwahlen |
| ↳ *Decay Detection* | `linear_decay_conifers_v1.0.pt` | Suppresses cells in decayed tissue (**Use decay analysis**) | Luca Zwahlen |
| **Ring Segmentation (Conifers)** | `linear_rings_conifers_v1.0.pt` | Annual ring boundary regression (default) | Katzenmaier et al. (in prep.) |
| **Ring Segmentation (Angiosperms)** | `linear_rings_angiosperms_v1.0.pt` | Annual ring boundary regression specialized for angiosperms | Katzenmaier et al. (in prep.) |

### Model Version History

The table below summarizes the evolution of all deep-learning models across plugin releases:

| Target | Model File Name | First Version | Latest Version | Notes / Lineage | Reference / Author |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Cell Segmentation** | `linear_cells_model.pth` | v0.1.0 | v0.2.1 | Original raw PyTorch weights | Katzenmaier et al. (2023) |
| | `linear_cells_conifers_v1.0.pt` | v0.2.2 | Current | Migrated to a self-contained model file | Luca Zwahlen |
| ↳ *Decay Detection* | `linear_decay_conifers_v1.0.pt` | v0.2.2 | Current | Suppresses cells in decayed tissue | Luca Zwahlen |
| **Ring Segmentation** | `linear_rings_model.pth` | v0.1.0 | v0.2.1 | Linear conifer rings; derived from circular angiosperm model | Katzenmaier et al. (2025) |
| | `LinearRingModel_v3_iterative.pt` | v0.2.0 | v0.2.1 | Linear conifer rings; adjusted to detect rings starting from manually edited ring | Katzenmaier et al. (2025) |
| | `linear_rings_conifers_v1.0.pt` | v0.2.2 | Current | Linear conifer rings (orig.: `LinearRingModel_Mask2Former_SwinT.pt`) | Katzenmaier et al. (in prep.) |
| | `linear_rings_angiosperms_v1.0.pt` | v0.2.2 | Current | Linear angiosperm rings (orig.: `LinearRingModel_Mask2Former_SwinT_Angiosperm.pt`) | Katzenmaier et al. (in prep.) |

### Downloading the Models

- The models are downloaded automatically the first time a model list is shown (detection widgets, rings editor). A dialog shows the progress and lets you cancel.
- If the download fails or is cancelled, the model lists stay empty. Select **File > IO Utilities > Download / Update ROXAS AI Assets** to download missing models or update them; open widgets list the models once it is done.
- Once downloaded, the models are kept on your computer and work without internet access.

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
