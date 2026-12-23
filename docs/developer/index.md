# In Depth

How ROXAS AI works internally, for interested users and developers. These pages record the mechanisms behind the widgets, the file formats and the full settings schema, so that the functionality can be followed without reading the code. They describe the **current behaviour** of the code; planned changes are marked as such.

To use ROXAS AI, the [User Guide](../user_guide/widgets.md), the [Tutorials](../tutorials/workflows.md) and the Reference are enough.

## Pages

| Page | Content |
| :--- | :--- |
| [Widgets & Groups](widgets_and_groups.md) | How the widget groups are built, every control of 0, 1, 2/4, 3A, 3B, 5, 6, 8, 9A and 9B, the shortcuts and the launcher. |
| [Saving & Traceability](saving_and_traceability.md) | How an open image is held, fingerprints, the `built_from` and `written` records, the file-light rules and what Save writes. |
| [File Formats](file_formats.md) | The files of an image, their encodings, the napari layers and all `.metadata.json` keys. |
| [Crossdating Internals](crossdating_internals.md) | Import and merging of crossdating files, how an image finds its file, and the visual crossdating widget (7) in full. |
| [Models & Assets](models_and_assets.md) | The model interface, post-processing, downloads, model versions and hardware use. |
| [Settings Schema](settings_schema.md) | Every key of `settings.json`, including internal ones, its upgrade logic and the Settings widget. |
| [Legacy Project Conversion](legacy_conversion.md) | How projects of older versions are detected and converted. |
| [Contributing](contributing.md) | Source installation, tests and building this documentation. |

## Documentation Conventions

- **Practical user pages** (Getting Started, User Guide, Tutorials) own workflows: what a feature is for, what to do, what users will see, and useful tips or screenshots. They avoid implementation terms such as module or function names, threads or fingerprints, and link from the relevant topic (and page ending, where used) to its In Depth counterpart.
- **Reference pages** are the canonical source for scientific and user-facing definitions, including variables, formulas, filters, thresholds, and citations. These topics are documented once in the Reference ([Output Variables](../reference/output_variables.md), [Measurement Methods](../reference/measurement_methods.md), [Segmentation Models](../reference/segmentation_models.md)); In Depth pages link to them rather than restating them.
- **In Depth pages** explain implementation mechanisms, data flow, and technical behavior, and describe the current behavior of the code; planned changes are marked as such. They complement rather than reproduce user workflows and link to the corresponding User Guide topic when practical instructions are useful.
- **User instructions** (click order, tips, screenshots) belong in practical user pages. New implementation notes go here first; practical user pages change when behavior visible to users changes.
- **Expandable notes** are optional supplements for concise, directly relevant explanations. Never make a collapsible note the only place to find a required step or consequential user-facing caveat.
- **Terms**: user pages say *image* for an anatomical image with all its files; In Depth pages use *sample*, the term of the code (`Sample`, `SamplePaths`). File names use the placeholder `<sample>` on both. The spelling is *crossdating*.
- Each In Depth page states at the top what it covers and that it describes the current behaviour.
