# Contributing

How to install ROXAS AI from source, run the tests and build this documentation. The regular installation for users is described in [Installation](../getting_started/installation.md).

## Source Installation

For contributing to the plugin or testing development branches, set up the environment as in [Installation](../getting_started/installation.md) (steps 1–3), then install the repository in editable mode with the test dependencies:

```bash
git clone https://github.com/roxas-ai/napari-roxas-ai.git
cd napari-roxas-ai
pip install -e ".[testing]"
```

- The `testing` extra (`pyproject.toml`) installs `tox`, `pytest`, `pytest-cov`, `pytest-qt`, a pinned `napari` and `pyqt6`.
- `napari-roxas` (`napari_roxas_ai._launcher:main`) starts napari with the plugin, as for users; see [Widgets & Groups → Launcher](widgets_and_groups.md#launcher).
- The settings file of an editable install is `src/napari_roxas_ai/_settings/settings.json`; see [Settings Schema](settings_schema.md).

## Tests

The tests are in `src/napari_roxas_ai/_tests/`. Run them from the repository root:

```bash
pytest
```

`tox.ini` defines the environments used in continuous integration (Python 3.10, 3.11 and 3.12 on Linux, macOS and Windows); each runs `pytest -v --color=yes --cov=napari_roxas_ai --cov-report=xml` with the `testing` extra.

## Building the Documentation

The documentation is built with MkDocs Material from `docs/` and `mkdocs.yml`:

```bash
pip install -e ".[docs]"
mkdocs serve            # live preview at http://127.0.0.1:8000
mkdocs build --strict   # fails on broken links and missing pages
```

The conventions for user pages and In Depth pages are described on the [In Depth start page](index.md).
