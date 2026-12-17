# Adding a file or a layer to a sample

How to add a sample file, a drawn output or a plugin layer without breaking
saving, the file lights or old projects. Read
[SAMPLE_SYSTEM.md](SAMPLE_SYSTEM.md) first.

Pick the case:

| You want | Example | Section |
|---|---|---|
| data saved with the sample and shown as a layer | CWT circles (`.cwt.json`) | [A](#a-a-data-file-shown-as-a-layer) |
| data saved with the sample, not shown | cells/rings data tables | [A](#a-a-data-file-shown-as-a-layer) without the layer steps |
| an output drawn on Save from other data | annotated image, xDating plot | [B](#b-an-output-drawn-on-save) |
| a layer that is not a file | ring years, an editor's working layer, overlays | [C](#c-a-layer-that-is-not-a-file) |
| a new metadata value | `rings_outmost_complete_year` | [D](#d-a-metadata-value) |

All paths below are under `src/napari_roxas_ai/_workspace/`.

## A. A data file shown as a layer

Modelled on the CWT circles (`files/cwt.py`).

1. **Its name.** Add a member to `Suffix` in `file_names.py` (e.g.
   `VESSELS = ".vessels.json"`). Names are fixed, not settings.
2. **Its path.** Add a property to `SamplePaths` in `paths.py`, named like the
   file (`def vessels(self): return self._with(Suffix.VESSELS)`).
   `SampleFile.path` looks the path up by the file's `name`.
3. **Its class**, in a module of `files/`. Subclass a base that fits:
   - `JsonFile` or `TableFile` (`files/tables.py`) for JSON or CSV: encoding,
     decoding and fingerprints are done;
   - else `DataFile`, implementing:
     - `decode(bytes)`;
     - `encode(content, paths)` (returning None writes no file);
     - `fingerprint(content)`: of the content as the file keeps it, so that
       writing then reading gives the same one.

   For a layer, also subclass `LayerFile`, set `kind` and implement
   `layer_from(content, metadata)`. It returns napari's `(data, attributes,
   layer_type)` tuple, or None to show no layer (e.g. turned off in the
   settings).
4. **Its layer kind.** Add a member to `Kind` in `keys.py`. Add it to
   `VIEW_ONLY` if users may only look at it, which is the case for every
   file's layer: its content comes from the sample, and edits would be lost.
5. **Its declaration** in `files/__init__.py`:
   ```python
   VESSELS = VesselsFile(
       "vessels",               # the SamplePaths attribute; its name in the records
       "Vessels Data",          # what the user sees (lights, progress)
       made_from=MEASURED_FROM, # files, Keys, OutsideInputs it is made from
       fix="measure again",     # what makes it again when it's out of date
   )
   ```
   - Add it to `SAMPLE_FILES` **after its inputs**: states are computed in
     that order and out of date spreads down.
   - For a layer, add it to `LAYER_FILES`: its position is the layer order,
     bottom first.
   - Export it in `files/__init__.py`'s and `_workspace/__init__.py`'s
     `__all__`.
6. **Where it's made.** The code that makes it sets the content and records
   what it was made from, so it isn't out of date:
   ```python
   sample.set_content(VESSELS, content)
   sample.built(built_from(VESSELS, inputs))  # inputs: {input: fingerprint}
   ```
   Save writes it from then on, and the workspace draws, redraws and removes
   its layer as its content changes. Never add or change the layer yourself.
7. **The saving widget.** Add it to `SHOWN_FILES` in
   `_saving/_samples_saving_widget.py`, where its light goes (three columns).
8. **Old projects.** If older versions had the file, add it to `RECORDED` in
   `_legacy_projects/_operations.py` (and to `LegacyNames` if its old name
   differs), so converted projects get its records.
9. **Tests.** In `_tests/test_files.py`, check that writing then reading
   gives the same content and fingerprint (see
   `test_the_cwt_data_is_json_rounded`). For a layer, extend
   `test_each_layer_kind_has_its_file`.

## B. An output drawn on Save

Modelled on the annotated image (`files/annotated.py`) and the xDating plot
(`files/reference_plot.py`).

1. Steps A1 and A2 (the suffix and the path).
2. A `RenderedFile` subclass implementing `draw(snapshot) -> Drawn`.
   - It draws from the snapshot's content (`snapshot.content(RINGS)`), never
     from layers.
   - It returns a note for the logs and any metadata values it found (e.g.
     the reference series it matched), which Save records.
3. Its declaration in `files/__init__.py`:
   - `needs`: what it can't be drawn without;
   - `needs_one_of`: of which one is needed;
   - `made_from`: everything that changes the drawing.

   For files outside the sample, such as the project's crossdating files,
   use an `OutsideInput` with a `fingerprint(paths)`
   (`CrossdatingFiles` in `files/reference_plot.py`).
4. Steps A5 (after its inputs in `SAMPLE_FILES`), A7 and A8.

Save redraws it whenever an input's fingerprint changed, or it was never
drawn. Settings that only change its look are not inputs, so changing them
redraws nothing (see `TODO.md`, force update).

## C. A layer that is not a file

Overlays, the ring years, an editor's working layer: shown, never saved.

1. Add a member to `Kind` in `keys.py`.
   - `VIEW_ONLY` if users may not edit it.
   - `GENERATED` if it's drawn from the sample. That only documents it: the
     code that adds it also removes it.
2. Add it through the workspace, which tags it with its kind:
   ```python
   layer = Workspace.of(viewer).add_points(Kind.MY_OVERLAY, data, name="...")
   ```
   Never call `viewer.add_*`; `test_strict_checks.py` fails on it.
3. Find it again with `Workspace.of(viewer).find(Kind.MY_OVERLAY)`, never by
   name.
4. Keep it in step with the sample:
   - redraw it on `sample.changed` (see the rings editor's `_follow`);
   - remove it when the sample closes (`Workspace.state_changed` with
     `workspace.sample is None`).

   Guard those handlers with `qt_alive`.
5. An editor's working layer with unapplied edits: set
   `Workspace.of(viewer).editing = layer` while it has them. Closing the
   sample then asks first.

## D. A metadata value

1. Add a member to `Key` and its `KeySpec` (type, and decimals for floats) in
   `keys.py`. Every `Key` needs one, and an import-time assert checks it.
2. Read it with `sample.metadata.get(Key.X)` and set it with
   `sample.set({Key.X: value})`. Never use the string.
3. If a file depends on it, add the `Key` to that file's `made_from`.

## What breaks if a step is skipped

| Skipped | Result |
|---|---|
| not in `SAMPLE_FILES` | never read, never saved, no light |
| listed before its inputs | wrong states: out of date doesn't spread to it |
| no `SamplePaths` property | `AttributeError` on load and save |
| no `made_from` | never out of date, whatever changes |
| no `sample.built(...)` where it's made | red: "not known what it was made from" |
| `fingerprint` differs between write and read | always yellow (unsaved) after loading |
| layer added with `viewer.add_*` | invisible to the workspace; `test_strict_checks` fails |
| layer changed directly instead of the sample | change lost: never saved, overwritten on redraw |
| not in `RECORDED` | converted old projects show it red |
| not in `SHOWN_FILES` | the saving widget fails to sort its lights |
