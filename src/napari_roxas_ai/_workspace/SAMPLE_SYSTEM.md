# The sample system: samples, the workspace and saving

How ROXAS AI holds, shows and saves a sample's data. Read this before
changing anything that touches a sample's files or the plugin's layers.

The module docstrings are the detailed reference, and this guide doesn't
repeat them:
- `src/napari_roxas_ai/_workspace/__init__.py`, `sample.py`, `workspace.py`;
- `files/__init__.py` and `files/base.py`.

To add a file or a layer, see [ADDING_SAMPLE_FILES.md](ADDING_SAMPLE_FILES.md).

## The idea: the sample is the source of truth

```
files on disk ──read──▶ Sample (in memory) ──draws──▶ napari layers (views)
      ▲                    │   ▲
      └──── Save ◀─────────┘   └── plugin code changes the sample only
```

- **`Sample`** (`_workspace/sample.py`) holds the content of every file of
  one sample: the scan, cells, rings, tables, CWT data and metadata. Nothing
  is written until Save.
- **`Workspace.of(viewer)`** (`_workspace/workspace.py`) shows one sample at
  a time and draws its layers from it (`LAYER_FILES`: scan, cells, rings,
  CWT circles).
  - Layers are views. Nothing reads them back: plugin code changes the
    sample, and the workspace redraws the layers.
  - Removing a layer only hides it. Removing the last scan, cells or rings
    layer closes the sample, asking first if there are unsaved changes.
- **Save** (`_saving/_operations.py`, `save_sample`) writes what changed, and
  only that, from a `SampleSnapshot`.
- **Batch code** uses the same `Sample` without a viewer and saves it the
  same way.

## Files and their state

Every file of a sample is declared once, in `_workspace/files/__init__.py`
(`SAMPLE_FILES`). Its class says how it is kept and saved
(`_workspace/files/base.py`):

| Kind | Files | Save |
|---|---|---|
| `InputFile` | the scan | never writes it |
| `DataFile` | cells, rings, metadata, cells/rings data, CWT circles | writes it when its content differs from the file |
| `RenderedFile` | annotated image, xDating plot | redraws it when its inputs changed |
| `LayerFile` (mixin) | scan, cells, rings, CWT circles | also shown as a layer (`kind`, `layer_from`) |

Each file declares its inputs in `made_from`. An input is one of:
- another file;
- a metadata `Key`;
- an `OutsideInput`: files outside the sample, such as the crossdating files.

Two records in the metadata give each file its state:
- **`built_from`**: the fingerprints of the inputs a file was made from.
  Segmenting, measuring and Save record them.
- **`written`**: the fingerprint a data file was written with. A different
  file on disk means it was changed outside the plugin.

The states (`FileState`), shown as the saving widget's lights:

| State | Meaning | Light |
|---|---|---|
| `SAVED` | the file holds what the sample has, made from current data | green |
| `UNSAVED` | the sample has changes: Save writes them | yellow |
| `REDRAWN` | a rendered file whose inputs changed: Save redraws it | yellow |
| `OUTDATED` | made from data that changed since: segment or measure again (`fix`) | red |
| `MISSING` | no file, and Save makes none | gray ✕ |

Out of date spreads down: a data file made from an out-of-date file is out of
date too. That's why `SAMPLE_FILES` lists inputs first.

A fingerprint is a sha1 of the content as the file keeps it. `current` is the
sample's and `on_disk` is the file's; a file is unsaved while they differ. An
edit that is undone leaves nothing to save.

## Recipes

**Open a sample in the viewer** (read in the background, then shown):
```python
from napari_roxas_ai._workspace import SamplePaths, Workspace

Workspace.of(viewer).open(SamplePaths(stem))   # returns a JobHandle
sample = Workspace.of(viewer).sample           # None until it is shown
```
The loading widget first closes the open sample, asking to save it
(`_saving.confirm_closing`).

**Read a sample without a viewer** (batch code, tests):
```python
from napari_roxas_ai._jobs import run_to_end
from napari_roxas_ai._workspace import Sample, SamplePaths

sample = run_to_end(Sample.read(SamplePaths(stem)))
```

**Change it.** Each change emits `sample.changed(file, keys)`, and the
workspace redraws the layers:
```python
from napari_roxas_ai._workspace import CELLS, SCAN, Key, built_from

sample.set_content(CELLS, cells)                # whole content, never in place
sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2004})  # metadata values
sample.built(built_from(CELLS, {SCAN: sample.fingerprint(SCAN)}))
```
- Record `built` whenever you make a file from others (segmenting,
  measuring); see `_measurements/_operations.py`, `record_measurement`.
- A new outermost year renumbers the ring years in the tables by itself.

**Save from the UI:**
```python
from napari_roxas_ai._saving import start_saving

start_saving(viewer)   # in the background, then sample.saved(result)
```

**Save in batch code** (as `_measurements/_batch_operations.py` does):
```python
from napari_roxas_ai._saving._operations import save_sample

result = run_to_end(save_sample(sample.snapshot()))
sample.saved(result)   # only if the sample lives on
```

**Write files outside Save** (preparation, conversion): record them so they
don't show as out of date:
```python
from napari_roxas_ai._workspace import record_files

record_files(paths, [CELLS, RINGS])
```

**Add a plugin layer that is not a file** (an editor's working layer, an
overlay):
```python
from napari_roxas_ai._workspace import Kind

layer = Workspace.of(viewer).add_shapes(Kind.RINGS_EDIT, data, name="...")
Workspace.of(viewer).find(Kind.RINGS_EDIT)   # find layers by kind, never by name
```

**Follow changes from a widget:**
```python
Workspace.of(viewer).state_changed.connect(self._on_workspace_changed)

def _on_workspace_changed(self):
    if not qt_alive(self):   # closed: its Qt objects are deleted
        return
    ...
```
- `Workspace.state_changed` fires when a sample is shown or closed, the
  layers change, or something about saving changes.
- `Sample.changed(file, keys)` tells what changed.
- A closed dock widget still gets signals until it's garbage collected, so
  guard the handlers with `qt_alive` (`_utils/_qt_alive.py`).

## Rules

Checked on the source by `_tests/test_strict_checks.py`:
- Layers are added through the workspace (`Workspace.add` / `add_*`), which
  gives them their `Kind`; never with `viewer.add_*`.
- Layers are found by kind (`Workspace.find`), never by name: names are what
  the user sees and can change.
- Metadata keys are `Key`s, never string literals.
- Layer features are assigned, never changed in place: an in-place write
  emits no event.

By design, and not checked:
- Plugin code changes the sample, never the scan, cells, rings or CWT
  layers. Their content comes from `Sample.set_content`, and
  `Workspace.add` refuses their kinds.
- One sample is open at a time: `Workspace.show` and `open` raise while one
  is.
- Settings that change a file's look are not inputs. Changing them doesn't
  make a file out of date.
