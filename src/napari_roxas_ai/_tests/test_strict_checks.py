"""
Rules of the plugin's code that are checked on its source.

- Layers are added through the workspace (``Workspace.add`` / ``add_*``),
  which gives them their kind; nowhere else.
- Layers are found by kind (``Workspace.find``), not by name: names are only
  what the user sees, and can be changed.
- Metadata keys are ``Key``s, not string literals: one name per key.
- Layer features are assigned, never changed in place: the workspace and the
  sample hear of a change by the ``features`` event, which an in-place write
  doesn't emit.
- No temporary code (``TBR_``, "to be removed") is left.
"""

import re
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]


def _sources(*excluded: str) -> list[Path]:
    return [
        path
        for path in sorted(PACKAGE.rglob("*.py"))
        if not any(part in excluded for part in path.relative_to(PACKAGE).parts)
    ]


def _violations(pattern: re.Pattern, paths: list[Path]) -> list[str]:
    return [
        f"{path.relative_to(PACKAGE)}:{number}: {line.strip()}"
        for path in paths
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        )
        if pattern.search(line)
    ]


LAYER_CREATION = re.compile(
    r"\bviewer\.add_(image|labels|points|shapes|vectors|surface|tracks)\("
    r"|\.add_layer\("
    r"|\blayers\.(append|insert|extend)\("
)

NAME_LOOKUP = re.compile(
    # viewer.layers["name"], viewer.layers[f"..."]
    r"""\blayers\[\s*f?["']"""
    # "name" in viewer.layers
    r"""|f?["'][^"']*["']\s+(not\s+)?in\s+[\w.]*\blayers\b"""
)

LITERAL_METADATA_KEY = re.compile(
    # metadata["key"], metadata.get("key"), ... (not samples_metadata[...])
    r"""\bmetadata\s*(\[|\.(get|pop|setdefault)\()\s*f?["']"""
)

IN_PLACE_FEATURES = re.compile(
    # layer.features["YEAR"] = ..., layer.features.loc[...] = ...
    r"\.features(\.(loc|iloc|at|iat))?\[[^\]]*\]\s*=(?!=)"
)

TEMPORARY = re.compile(r"\bTBR_")


@pytest.mark.parametrize(
    "pattern, excluded",
    [
        pytest.param(LAYER_CREATION, ("_tests", "_workspace"), id="creation"),
        pytest.param(NAME_LOOKUP, ("_tests",), id="name-lookup"),
        pytest.param(
            LITERAL_METADATA_KEY, ("_tests",), id="literal-metadata-key"
        ),
        pytest.param(IN_PLACE_FEATURES, ("_tests",), id="in-place-features"),
        pytest.param(TEMPORARY, ("_tests",), id="temporary"),
    ],
)
def test_plugin_code_follows_the_rules(pattern, excluded):
    assert _violations(pattern, _sources(*excluded)) == []


def test_the_checks_catch_what_they_are_meant_to():
    for line in (
        "viewer.add_labels(data)",
        "self._viewer.add_layer(layer)",
        "viewer.layers.insert(0, layer)",
    ):
        assert LAYER_CREATION.search(line), line
    for line in (
        'viewer.layers["Rings Years"]',
        "self._viewer.layers[f'{name}.cells']",
        '"Rings Modification" in self._viewer.layers',
        "'Cells Modification' not in viewer.layers",
    ):
        assert NAME_LOOKUP.search(line), line
    for line in (
        'layer.metadata["rings_outmost_complete_year"]',
        "metadata.get('sample_name')",
    ):
        assert LITERAL_METADATA_KEY.search(line), line
    for line in (
        'layer.features["YEAR"] = years',
        "rings.features.loc[0, 'YEAR'] = 2000",
    ):
        assert IN_PLACE_FEATURES.search(line), line
    assert TEMPORARY.search("Workspace.TBR_mirror")
    for line in (
        "sample.metadata.get(Key.SAMPLE_NAME)",
        'samples_metadata["fields"]',
        'layer.features = layer.features.assign(YEAR=years)',
        'years = layer.features["YEAR"]',
        'layer.features["YEAR"] == 2000',
    ):
        assert not LITERAL_METADATA_KEY.search(line), line
        assert not IN_PLACE_FEATURES.search(line), line
    for line in (
        "Workspace.of(viewer).add_labels(Kind.CELLS, data)",
        "self._workspace.add_points(Kind.RINGS_YEARS)",
        "layer in viewer.layers",
    ):
        assert not LAYER_CREATION.search(line), line
        assert not NAME_LOOKUP.search(line), line
