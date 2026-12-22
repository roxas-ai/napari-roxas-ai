# Welcome to ROXAS AI

**ROXAS AI** is an **open-source, Python-based** tool designed to streamline quantitative wood anatomy (QWA) and dendrochronology research. Built as an extensible plugin for the [napari](https://napari.org) multi-dimensional image viewer, it enables researchers to efficiently extract anatomical traits and establish high-resolution time series of cell measurements within dated tree rings.

Currently optimized for **linear conifer anatomies** (with **linear angiosperm anatomies** currently in development), ROXAS AI provides an end-to-end workflow—from automated image segmentation to visual crossdating—on **Windows, macOS, and Linux**.

---

## Why ROXAS AI?

ROXAS AI was developed to modernize and expand upon the foundations of the [classical ROXAS implementation](https://roxas.wsl.ch). It addresses key limitations of classical workflows to make wood anatomy more accessible, automated, and scalable:

<div class="grid cards" markdown>

-   :material-laptop: **Cross-Platform Accessibility**

    ---

    Runs natively on **Windows, macOS, and Linux**, bringing quantitative wood anatomy to all operating systems.

-   :material-open-source-initiative: **Open Science & Powerful Viewing**

    ---

    Built on the open-source **napari** image viewer, completely eliminating dependencies on proprietary commercial software (such as Image-Pro Plus).

-   :material-brain: **Modern AI Segmentation**

    ---

    Leverages specialized deep-learning neural networks to segment cell lumens and ring boundaries with high accuracy and minimal manual editing.

-   :material-lightning-bolt: **Intuitive End-to-End Workflow**

    ---

    Combines batch preparation, interactive raster/vector curation, visual crossdating, and trait extraction into a streamlined, user-friendly interface.

</div>

---

## High-Level Workflow

ROXAS AI guides you through an end-to-end pipeline from raw wood cross-section images to structured anatomical datasets:

```mermaid
flowchart TD
    A["<b>1. Prepare Images</b><br/>Standardize files & metadata"] --> B["<b>2. AI Segmentation</b><br/>Detect cells & ring boundaries"]
    B --> C["<b>3. Interactive Curation</b><br/>Review & crossdate rings"]
    C --> D["<b>4. Trait Measurement</b><br/>Export CSV tables & plots"]
```

---

## Documentation Overview

Explore the sections below to get started:

<div class="grid cards" markdown>

-   :material-rocket-launch: **[Getting Started](getting_started/installation.md)**

    ---

    Installation instructions via Conda or pip, hardware acceleration setup, how to launch the plugin, and a [5-minute Quickstart](getting_started/quickstart.md).

-   :material-widgets: **[User Guide](user_guide/widgets.md)**

    ---

    The widget groups for [batch operations](user_guide/batch_operations.md) and [manual editing](user_guide/manual_editing.md), [visual crossdating](user_guide/crossdating.md), and [settings](user_guide/settings.md).

-   :material-book-open-page-variant: **[Tutorials](tutorials/workflows.md)**

    ---

    Step-by-step guides covering single-image analysis and high-throughput batch processing pipelines.

-   :material-code-json: **[Reference](reference/output_variables.md)**

    ---

    [Output variables](reference/output_variables.md), [measurement methods](reference/measurement_methods.md), [files & folders](reference/files_and_folders.md), [deep-learning models](reference/segmentation_models.md), and [shortcuts](reference/shortcuts.md).

-   :material-cog-outline: **[In Depth](developer/index.md)**

    ---

    How ROXAS AI works internally, for interested users and developers: widget mechanisms, file formats, the full settings schema, and contributing.

</div>

---

## Scientific Background & Citation

If you use **ROXAS AI** in your research, please cite the following publications:

1. **Katzenmaier, M., Garnot, V. S. F., Wegner, J. D., & von Arx, G. (2025).**
   *Towards ROXAS AI: automatic multi-species ring boundaries segmentation as regression in anatomical images.* Frontiers in Plant Science, 16, 1516635.
   [doi:10.3389/fpls.2025.1516635](https://doi.org/10.3389/fpls.2025.1516635)

2. **Katzenmaier, M., Sainte Fare Garnot, V., Björklund, J., Schneider, L., Wegner, J. D., & von Arx, G. (2023).**
   *Towards ROXAS AI: deep learning for faster and more accurate conifer cell analysis.* Dendrochronologia, 81, 126126.
   [doi:10.1016/j.dendro.2023.126126](https://doi.org/10.1016/j.dendro.2023.126126)

3. **von Arx, G., & Carrer, M. (2014).**
   *ROXAS - A new tool to build datasets of many thousand computerized wood-anatomical features per sample.* Dendrochronologia, 32(3), 290–293.
   [doi:10.1016/j.dendro.2013.12.001](https://doi.org/10.1016/j.dendro.2013.12.001)

---

## Support & Contributing

ROXAS AI is actively developed and maintained by the **Dendrosciences Group** at the **Swiss Federal Research Institute WSL**.

* **Source Code & Issue Tracker**: [GitHub Repository (roxas-ai/napari-roxas-ai)](https://github.com/roxas-ai/napari-roxas-ai)
* **Bug Reports & Feature Requests**: Please submit an issue on GitHub with steps to reproduce and system information.
* **License**: Released under the [GNU General Public License v3.0 (GPLv3)](https://github.com/roxas-ai/napari-roxas-ai/blob/main/LICENSE).
