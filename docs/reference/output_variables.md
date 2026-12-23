# Output Variables

The variables in the measurement tables `<sample>.cells_data.csv` and `<sample>.rings_data.csv`, and how to open these tables. How each variable is measured is described in [Measurement Methods](measurement_methods.md).

## Image Orientation & Coordinates

Linear input images have to be oriented with +/- horizontal rings and the bark side at the bottom. In napari and exported tables, coordinates use row-major `(y, x)` pixel coordinates (origin `(0, 0)` at the top-left), where row index `y` increases downward towards the bark and column index `x` increases from left to right across the radial section.

## Output Variables (Acronyms)

The output tables (`.cells_data.csv` and `.rings_data.csv`) use standardized acronyms. Most measurements are provided in **micrometers ($\mu\text{m}$)** or **square micrometers ($\mu\text{m}^2$)**.

### Missing Values & Error Codes
Missing values or empty fields are left **blank (NA)** in the CSV output to ensure compatibility with modern data analysis tools like R and Python.

---

## CSV Table Formatting & Regional Settings {: #csv-table-formatting-regional-settings }

To ensure scientific reproducibility and seamless exchange between different research groups, operating systems, and scripting pipelines (R, Python, GIS, dendrochronology software), ROXAS AI writes all tabular files using an **invariant scientific standard**:

* **Decimal Separator**: Period (`.`) for all floating-point numbers.
* **Column Delimiter**: Semicolon (`;`) for all table columns.
* **Text Encoding**: UTF-8 with Byte Order Mark (`utf-8-sig`) to ensure special characters (e.g. $\mu\text{m}$, °, $\text{mm}^2$) render without corruption.

??? warning "Why do numbers look strange (`XXX.XXX.XXX`) in Excel or spreadsheet software?"
    In regional operating system settings where comma (`,`) is the decimal separator and period (`.`) is the **digit grouping / thousands separator**, Microsoft Excel interprets the decimal periods (`.`) in standard CSV files as thousands grouping symbols when opened directly (e.g. parsing `123.456` as `123456` or `123.456.000`).
    
    To resolve this, you can either **import files cleanly** or **permanently adjust your system/Excel settings** as described below.

=== "Option 1: Quick Import (File-by-File)"

    Use this method if you do not wish to modify any global system or Excel settings.

    === "Microsoft Excel (Power Query Import)"
        1. Open Excel and open a blank workbook.
        2. Navigate to the **Data** tab $\rightarrow$ click **From Text/CSV** (or *Get Data $\rightarrow$ From File $\rightarrow$ From Text/CSV*).
        3. Select your `<sample>.cells_data.csv` or `<sample>.rings_data.csv` file.
        4. In the preview window, verify that **Delimiter** is set to **Semicolon**.
        5. If Excel defaults to comma decimals, click **Transform Data**:
            * Select the numerical columns $\rightarrow$ right-click any column header.
            * Choose **Change Type $\rightarrow$ Using Locale...**.
            * Select Data Type: **Decimal Number**, Locale: **English (United States)**.
        6. Click **Close & Load**.

    === "LibreOffice Calc (Free & Open Source)"
        1. In LibreOffice Calc, go to **File $\rightarrow$ Open** and choose your `.csv` file.
        2. In the automatic **Text Import** dialog:
            * Under *Separator Options*, check **Semicolon** (uncheck *Comma*).
            * Under *Fields*, the preview table displays columns. Numbers with period decimals will be recognized cleanly.
        3. Click **OK**.

    === "R / Python Pipelines"
        Scientific data packages load invariant CSV files with standard one-line commands:

        ```r
        # R (semicolon delimiter with standard period decimal)
        cells_df <- read.csv2("sample_01.cells_data.csv", dec = ".")
        rings_df <- read.csv2("sample_01.rings_data.csv", dec = ".")
        ```

        ```python
        # Python / pandas
        import pandas as pd
        cells_df = pd.read_csv("sample_01.cells_data.csv", sep=";")
        rings_df = pd.read_csv("sample_01.rings_data.csv", sep=";")
        ```

=== "Option 2: Permanent Setup (Double-Click Ready)"

    Configure your system once so that double-clicking **any** ROXAS AI CSV output file immediately opens in Excel with correctly aligned columns and true decimal numbers.

    === "A: Windows Regional Settings (System-Wide)"
        Windows passes its regional list and decimal separators directly to Excel when files are opened by double-clicking:
        
        1. Press <kbd>Win</kbd> + <kbd>R</kbd>, type `intl.cpl`, and press **Enter** (opens Windows *Region* settings).
        2. On the *Formats* tab, click **Additional settings...** (bottom right).
        3. Under the **Numbers** tab, configure:
            * **Decimal symbol**: `.` (Period)
            * **Digit grouping symbol**: `'` (Apostrophe), `,` (Comma), or space (using an apostrophe or space avoids any symbol collision with period decimals)
            * **List separator**: `;` (Semicolon — matches ROXAS AI's standard table delimiter)
        4. Click **Apply** and **OK**.
        5. *Result*: Double-clicking any `.cells_data.csv` or `.rings_data.csv` in Windows Explorer opens directly in Excel with proper column separation and true decimal values.

    === "B: Excel-Only Settings (Leaves Windows Intact)"
        If you want to keep Windows regional dates/currency unchanged but want Excel to always use standard decimal points:

        1. In Microsoft Excel, open **File $\rightarrow$ Options**.
        2. Click **Advanced** in the left sidebar.
        3. Under **Editing options**, uncheck **"Use system separators"**.
        4. Set:
            * **Decimal separator**: `.` (Period)
            * **Thousands separator**: `,` (Comma) or `'` (Apostrophe)
        5. Click **OK**.

    === "C: LibreOffice Calc (Persistent Memory)"
        LibreOffice remembers your import settings automatically:
        
        1. Open any `.csv` file once and check **Semicolon** in the *Text Import* dialog.
        2. Ensure *Locale setting* under **Tools $\rightarrow$ Options $\rightarrow$ Language Settings $\rightarrow$ Languages** is set to standard decimal formatting.
        3. LibreOffice will retain these settings for all future file openings.

---

### Ring-Level Output (`.rings_data.csv`)

| Acronym | Description | Unit | Details |
| :--- | :--- | :--- | :--- |
| `ID` | Sample ID | - | Unique identifier for the sample. |
| `YEAR` | Ring Affiliation | - | Calendar year of the tree ring. |
| `RA` | Ring Area | $\text{mm}^2$ | Area of the analyzed ring. |
| `MRW` | Mean Ring Width | $\mu\text{m}$ | Corrected for inclined ring boundaries. |
| `CNO` | Number of Cells | count | Total cells in the tree ring. |
| `CD` | Cell Density | no./$\text{mm}^2$ | Number of cells per $\text{mm}^2$. |
| `CTA` | Cumulative Transsectional Area | $\text{mm}^2$ | Cumulative area of all counted cells. |
| `RCTA` | Conductive Area Percentage | % | `CTA` / `RA`. |
| `MLA` | Mean Lumen Area | $\mu\text{m}^2$ | Mean cell lumen area in the ring. |
| `MINLA` | Minimum Lumen Area | $\mu\text{m}^2$ | Minimum cell lumen area in the ring. |
| `MAXLA` | Maximum Lumen Area | $\mu\text{m}^2$ | Maximum cell lumen area in the ring. |
| `KH` | Hydraulic Conductance | $\text{m}^4\,\text{s}^{-1}\,\text{MPa}^{-1}$ | Theoretical (Poiseuille) adjusted for elliptical tubes. |
| `KS` | Specific Hydraulic Conductivity | $\text{m}^2\,\text{s}^{-1}\,\text{MPa}^{-1}$ | `KH` / `RA` (assuming tube length of 1m). |
| `RVGI` | Vessel Grouping Index | index | Mean cells per group (Carlquist 2001). |
| `RVSF` | Vessel Solitary Fraction | % | Fraction of solitary cells vs all cells. |
| `RGSGV` | Group Size of Grouped Cells | index | Mean size of non-solitary cell groups. |
| `AOIAR` | Area of Interest (Ring) | $\text{mm}^2$ | Area of interest within the ring. |
| `RAOIAR` | Relative Area of Interest | % | Percentage of ring area covered by area of interest. |
| `CWTPI` | Cell Wall Thickness - Pith | $\mu\text{m}$ | Inner wall facing towards the pith. |
| `CWTBA` | Cell Wall Thickness - Bark | $\mu\text{m}$ | Outer wall facing towards the bark. |
| `CWTLE` | Cell Wall Thickness - Left | $\mu\text{m}$ | Measured with bark at the bottom. |
| `CWTRI` | Cell Wall Thickness - Right | $\mu\text{m}$ | Measured with bark at the bottom. |
| `CWTTAN` | Tangential Wall Thickness | $\mu\text{m}$ | Mean of pith and bark sides: (`[CWTPI+CWTBA]/2`; or single valid side if one is NA). |
| `CWTRAD` | Radial Wall Thickness | $\mu\text{m}$ | Mean of left and right sides: (`[CWTLE+CWTRI]/2`; or single valid side if one is NA). |
| `CWTALL` | Overall Wall Thickness | $\mu\text{m}$ | Mean of all sides: (`[CWTRAD+CWTTAN]/2`; or single valid side if one is NA). |
| `RTSR` | Radial Thickness-to-Span Ratio | ratio | Mork's index; ratio between 4x `CWTTAN` and radial diameter (Denne 1989). |
| `CTSR` | Circular Thickness-to-Span Ratio | ratio | Ratio between 4x `CWTALL` and area-equivalent circle diameter. |
| `DHW` | Hydraulic Diameter (W) | $\mu\text{m}$ | Mean per ring (Kolb & Sperry 1999). |
| `DHM` | Hydraulic Diameter (M) | $\mu\text{m}$ | Mean per ring (Tyree & Zimmermann 2002). |
| `DRAD` | Mean Radial Diameter | $\mu\text{m}$ | Measured bark-to-pith, corrected for inclination. |
| `DTAN` | Mean Tangential Diameter | $\mu\text{m}$ | Measured tangentially to pith, corrected for inclination. |
| `TB2` | Reinforcement Index $(t/b)^2$ | index | Hacke et al. 2001; uses the smaller of rad/tan values. |
| `CWA` | Cell Wall Area | $\mu\text{m}^2$ | Mean per ring; may include pit artefacts. |
| `RWD` | Relative Anatomical Density | ratio | Mean of `CWA` / (`CWA` + `LA`) per ring. |

The ring boundaries themselves are not part of this table; they are kept in `<sample>.rings.svg` (see [Files & Folders](files_and_folders.md)).

---

### Cell-Level Output (`.cells_data.csv`)

| Acronym | Description | Unit | Details |
| :--- | :--- | :--- | :--- |
| `ID` | Sample ID | - | Unique identifier for the sample. |
| `CID` | Cell ID | - | Unique cell identifier within the sample. |
| `YEAR` | Ring Affiliation | - | Calendar year of cell formation. |
| `LA` | Cell Lumen Area | $\mu\text{m}^2$ | - |
| `XPIX` | X-Coordinate | pixels | Center of cell (0/0 is top-left corner). |
| `YPIX` | Y-Coordinate | pixels | Center of cell (0/0 is top-left corner). |
| `RADDISTR` | Radial Distance (Ring) | $\mu\text{m}$ | Distance of cell center from inner ring boundary. |
| `RRADDISTR` | Relative Radial Position | % | 0.00 (proximal boundary) to 100.00 (distal boundary). |
| `NBRNO` | Neighbor Number | count | Number of cells in the group this cell belongs to. |
| `NBRID` | Neighbor IDs | - | IDs of all cells in the same group (blank if solitary). |
| `ASP` | Aspect Ratio | ratio | Major axis / minor axis of equivalent ellipse. |
| `MAJAX` | Major Axis Deviation | degrees | Angular deviation from line towards X/Y origin. |
| `KH` | Hydraulic Conductance | $\text{m}^4\,\text{s}^{-1}\,\text{MPa}^{-1}$ | Theoretical conductance per cell. |
| `AOI` | Area of Interest | boolean | Flag indicating whether the cell lies within the area of interest. |
| `CWTPI` | Cell Wall Thickness - Pith | $\mu\text{m}$ | Facing towards the pith. |
| `CWTBA` | Cell Wall Thickness - Bark | $\mu\text{m}$ | Facing towards the bark. |
| `CWTLE` | Cell Wall Thickness - Left | $\mu\text{m}$ | Measured with bark at bottom. |
| `CWTRI` | Cell Wall Thickness - Right | $\mu\text{m}$ | Measured with bark at bottom. |
| `CWTTAN` | Tangential Wall Thickness | $\mu\text{m}$ | Mean of (`[CWTPI+CWTBA]/2`; or single valid side if one is NA). |
| `CWTRAD` | Radial Wall Thickness | $\mu\text{m}$ | Mean of (`[CWTLE+CWTRI]/2`; or single valid side if one is NA). |
| `CWTALL` | Overall Wall Thickness | $\mu\text{m}$ | Mean of (`[CWTRAD+CWTTAN]/2`; or single valid side if one is NA). |
| `RTSR` | Radial Thickness-to-Span Ratio | ratio | Mork's index per cell (Denne 1989). |
| `CTSR` | Circular Thickness-to-Span Ratio | ratio | Circular ratio per cell. |
| `DH` | Hydraulic Diameter | $\mu\text{m}$ | Corrected for elliptical shape (Lewis & Boose 1995). |
| `DRAD` | Radial Diameter | $\mu\text{m}$ | Bark-to-pith direction, corrected for inclination. |
| `DTAN` | Tangential Diameter | $\mu\text{m}$ | Tangential to pith, corrected for inclination. |
| `TB2` | Reinforcement Index $(t/b)^2$ | index | Cell wall reinforcement index (t/b)^2 (Hacke et al. 2001). |
| `CWA` | Cell Wall Area | $\mu\text{m}^2$ | Wall area per cell; may include pit artefacts. |
| `RWD` | Relative Anatomical Density | ratio | Cell-level `CWA` / (`CWA` + `LA`). |

The literature cited in these tables is listed in [Measurement Methods → References](measurement_methods.md#references).
