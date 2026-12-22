# Measurement Methods

How ROXAS AI measures the variables in the output tables: the formulas, the cell wall thickness quality-control filters and the literature they are based on. The variables themselves are listed in [Output Variables](output_variables.md). The parameters of these methods can be changed in [Settings → Advanced](../user_guide/settings.md).

---

## Theoretical Hydraulic Conductance (`KH`)

Theoretical hydraulic conductance is approximated using Poiseuille's law adjusted for elliptical tubes (Nonweiler 1975):

$$ \text{KH} = \frac{\text{LA}_{\text{m}^2} \cdot m^2}{\nu \cdot k} $$

Where:

- $\text{LA}_{\text{m}^2}$: Cell lumen area converted to square meters ($\text{LA}_{\text{m}^2} = \text{LA} \cdot 10^{-12}\,\text{m}^2$).
- $m$: Mean hydraulic radius defined as lumen area divided by ellipse circumference ($m = \text{LA}_{\text{m}^2} / C$, in meters). The circumference $C$ is computed using Ramanujan's formula: $C \approx \pi \left[ 3(a + b) - \sqrt{(3a + b)(a + 3b)} \right]$, where $a = \sqrt{\text{ASP} \cdot \text{LA}_{\text{m}^2} / \pi}$ is the semi-major axis and $b = \text{LA}_{\text{m}^2} / (\pi a)$ is the semi-minor axis in meters.
- $k$: Geometric form factor for elliptical cross-sections (Nonweiler 1975): $k = \frac{4}{1 + \sqrt{1 - e^4}}$, where $e = \sqrt{\frac{a^2 - b^2}{a^2}}$ is the elliptical eccentricity ($e \in [0, 1)$).
- $\nu$: Dynamic viscosity of water at 20°C ($1.002 \cdot 10^{-9}\,\text{MPa}\cdot\text{s}$, equivalent to $1.002 \cdot 10^{-3}\,\text{Pa}\cdot\text{s}$).

For ring-level summaries, `KH` is calculated as the sum of all individual cell conductances in that annual ring:

$$ \text{KH}_{\text{ring}} = \sum_{i=1}^{\text{CNO}} \text{KH}_i $$

---

## Specific Hydraulic Conductivity (`KS`)

Specific hydraulic conductivity normalizes the ring's theoretical conductance by the total cross-sectional ring area `RA` (assuming a reference conduit length of 1 meter):

$$ \text{KS} = \frac{\text{KH}_{\text{ring}}}{\text{RA}_{\text{m}^2}} = \frac{\text{KH}_{\text{ring}}}{\text{RA} \cdot 10^{-6}} $$

Where:

- $\text{KH}_{\text{ring}}$: Cumulative theoretical conductance ($\text{m}^4\,\text{s}^{-1}\,\text{MPa}^{-1}$).
- `RA`: Analyzed ring area in $\text{mm}^2$ (converted to $\text{m}^2$ via $10^{-6}$).
- Output unit: $\text{m}^2\,\text{s}^{-1}\,\text{MPa}^{-1}$.

---

## Conduit & Ring Hydraulic Diameters (`DH`, `DHW`, `DHM`)

### Cell-Level Hydraulic Diameter (`DH`)

For an elliptical lumen, the hydraulic diameter is calculated following Lewis & Boose (1995):

$$ \text{DH} = \sqrt{\frac{2 \cdot a_{\mu\text{m}}^2 \cdot b_{\mu\text{m}}^2}{a_{\mu\text{m}}^2 + b_{\mu\text{m}}^2}} $$

Where $a_{\mu\text{m}} = 2 \cdot a_{\text{semi}}$ and $b_{\mu\text{m}} = 2 \cdot b_{\text{semi}}$ are the full major and minor axis diameters of the lumen in micrometers ($\mu\text{m}$).

### Ring-Level Weighted Hydraulic Diameter (`DHW`)

The conductively weighted mean hydraulic diameter per tree ring emphasizes hydraulically dominant conduits (Sperry et al. 1994; Kolb & Sperry 1999):

$$ \text{DHW} = \frac{\sum_{i=1}^N \text{DH}_i^5}{\sum_{i=1}^N \text{DH}_i^4} $$

### Ring-Level Mean Hydraulic Diameter (`DHM`)

The mean conduit diameter corresponding to the average Hagen-Poiseuille fourth-power conductance (Tyree & Zimmermann 2002):

$$ \text{DHM} = \left( \frac{1}{N} \sum_{i=1}^N \text{DH}_i^4 \right)^{1/4} $$

---

## Vessel Grouping Metrics (`RVGI`, `RVSF`, `RGSGV`)

In angiosperm wood, xylem vessels may appear as solitary conduits or grouped into pore multiples and clusters (Carlquist 2001). 

### How Vessel Grouping Analysis Works
ROXAS AI identifies vessel groupings based on spatial proximity between adjacent vessel lumina:

1. **Cluster Separation Threshold**: Two vessels are considered connected within the same group if the spatial separation between their lumen perimeters is less than or equal to `cluster_dbl_cwt_threshold` (default: `3.0` $\mu\text{m}$, approximating intervening double cell wall thickness).
2. **Cluster Topology**: Contiguous networks of connected vessels are clustered together into discrete grouping units.
3. **Topological Indices**: From these clusters, standardized vessel grouping indices (Carlquist 2001) are computed:
    - **Vessel Grouping Index (`RVGI`, ratio):** Average number of vessels per grouping unit (solitary vessels count as a group of 1): $\text{RVGI} = \frac{N_{\text{total vessels}}}{N_{\text{groups}}}$.
    - **Vessel Solitary Fraction (`RVSF`, %):** Percentage of solitary vessels relative to all vessels: $\text{RVSF} = 100 \cdot \frac{N_{\text{solitary vessels}}}{N_{\text{total vessels}}}$.
    - **Mean Group Size of Grouped Vessels (`RGSGV`, index):** Mean number of vessels per cluster considering only non-solitary groups ($\text{size} > 1$).

*(Note: For conifer tracheid samples, vessel grouping metrics are not applicable and are populated with blank / NA).*

---

## Cell Wall Thickness (`CWT`) Quality Control & Filtering

To obtain robust, artifact-free anatomical measurements, ROXAS AI applies automated multi-stage quality control filters to all raw cell wall thickness measurements.

### 1. Wall Definitions & Measurement Integration (Figure 1) {: #1-wall-definitions-measurement-integration }

![Wall Definitions and Measurement Integration](../assets/reference/cwt_measurements_definitions.png){ width="80%" }

*Figure 1: Definition of tangential and radial wall orientations and the central measurement integration span.*

#### Cell Wall Identification Algorithm
To measure the cell wall thickness of individual cells from segmented lumen masks, ROXAS AI uses an automated Euclidean distance and watershed-based approach:

1. **Lumen Boundaries & Euclidean Distance Mask:** Based on the segmented cell lumina, an inverted binary mask is created where background and cell walls are foreground pixels. A Euclidean distance transform is calculated across this mask, computing the exact spatial distance of every wall pixel to the nearest cell lumen boundary.
2. **Watershed Mask & Middle Lamella Approximation:** A watershed segmentation algorithm is computed between adjacent cell lumina to detect the contact boundary (the watershed line) between neighboring tracheids. Following Prendin et al. (2017), the exact position of the middle lamella separating two adjacent cells cannot be resolved directly from optical lumen contours alone; it is therefore geometrically approximated by assuming that each wall of two adjacent sharing cells has equal thickness (i.e., the middle lamella is located equidistant between the two lumina along the watershed ridge).
3. **Lateral Integration:** For each of the four anatomical wall sectors (`CWTPI`, `CWTBA`, `CWTLE`, `CWTRI`), distance values are sampled along the watershed line. To avoid geometric distortion at rounded cell corners, measurements are laterally integrated over the central portion of the wall (defined by `relwidth_cwt_integration`, default: `0.75` / 75%).

#### Wall Sectors & Aggregated Metrics
For each conifer tracheid, cell walls are measured across four distinct anatomical orientations:

- **Tangential walls:** `CWTPI` (pith-facing, top) and `CWTBA` (bark-facing, bottom).
- **Radial walls:** `CWTLE` (left) and `CWTRI` (right).
- **Integration span:** Wall thicknesses are integrated over the central span of each wall segment (defined by `relwidth_cwt_integration`, default: `0.75`) to avoid corner-rounding biases.
- **Aggregated metrics:**
    - Tangential mean: `CWTTAN` = (`CWTPI` + `CWTBA`) / 2; or single valid side if one is NA.
    - Radial mean: `CWTRAD` = (`CWTLE` + `CWTRI`) / 2; or single valid side if one is NA.
    - Overall mean: `CWTALL` = (`CWTTAN` + `CWTRAD`) / 2; or single valid side if one is NA.

### 2. Global IQR Distribution Filter / Tukey's Fences (Figure 2) {: #2-global-iqr-distribution-filter }

![Global IQR Distribution Filter](../assets/reference/cwt_iqr_filter.png){ width="80%" }

*Figure 2: Global IQR outlier filtering based on lower and upper Tukey's fences.*

To exclude segmentation debris, extreme clumps, or sub-pixel erosion artifacts, measurements are filtered against population-wide distributions computed independently for tangential walls (`CWTPI`, `CWTBA`) and radial walls (`CWTLE`, `CWTRI`), based on the Interquartile Range ($\text{IQR} = Q_3 - Q_1$):

- **Lower Limit:** $\max(Q_1 - 1.5 \cdot \text{IQR},\, 1\text{ pixel in }\mu\text{m})$ (controlled by `lower_limit_cwt_iqr_multiplier`, default: `1.5`)
- **Upper Limit:** $Q_3 + 3.0 \cdot \text{IQR}$ (controlled by `upper_limit_cwt_iqr_multiplier`, default: `3.0`)
- Values falling outside **Lower Limit:** or **Upper Limit:** are set to **blank (NA)**.

### 3. Opposite Wall Ratio Filter & Percentile Exception (Figure 3) {: #3-opposite-wall-ratio-filter }

![Opposite Wall Ratio Filter](../assets/reference/cwt_opposite_wall_ration_filter.png){ width="80%" }

*Figure 3: Opposite wall ratio filter identifying and removing inflated wall measurements bordering ray cells.*

In conifer xylem, opposing walls of a single tracheid have comparable thicknesses unless bordering a different anatomical structure (such as unsegmented wood ray parenchyma cells) or an intercellular gap.

- **Standard Ratio Rule:** If the thickness of one wall exceeds `opposite_cwt_ratio_limit` $\cdot$ opposing wall thickness (default threshold: `1.5`), the larger wall is flagged for potential exclusion (**NA**), while the valid opposing side is retained.
- **Ray Artifacts & Wall Inflation:** Wood rays run radially from pith to bark, meaning unsegmented ray contacts almost exclusively inflate **radial walls** (`CWTLE`, `CWTRI`, `CWTRAD`). Because the distance-to-watershed method assumes equal double-wall thickness between adjacent detected lumina (Prendin et al. 2017), the entire ray gap between two tracheid files is assigned as a single inflated tracheid wall. In earlywood, an unsegmented ray contact inflates thin tracheid walls ($\sim 1.5\text{--}2.5\ \mu\text{m}$) to $\sim 3.5\text{--}5.0\ \mu\text{m}$ (asymmetry ratio $\ge 1.5\text{--}2.0\times$); in latewood, walls inflate from $\sim 5.0\text{--}8.0\ \mu\text{m}$ to $\ge 8.0\text{--}12.0\ \mu\text{m}$.
- **Percentile Exception Threshold (`opposite_cwt_percentile_exception`):** To avoid falsely rejecting clean, thin earlywood walls due to benign natural ratio variations, the filter only activates when the thicker wall exceeds an empirical percentile cutoff (default: `0.60` / 60th percentile). This cutoff is calculated independently from the sample-wide distributions of tangential (`CWTPI` + `CWTBA`) and radial (`CWTLE` + `CWTRI`) walls immediately after IQR filtering. Walls thinner than the 60th percentile are protected from rejection, while walls exceeding the threshold that display opposite-side asymmetry (ratio > `opposite_cwt_ratio_limit`) are discarded.

### 4. Adjacent Wall Ratio Filter (Figure 4) {: #4-adjacent-wall-ratio-filter }

![Adjacent Wall Ratio Filter](../assets/reference/cwt_adjacent_wall_ratio_filter.png){ width="80%" }

*Figure 4: Adjacent wall ratio filter detecting and discarding local segmentation anomalies.*

Protects against severe local segmentation anomalies (e.g., pit aperture artifacts, small pollutions, tracheids sandwiched between two rays) that disproportionately distort a single wall relative to the tracheid's perpendicular dimensions.

- **Rule:** If an individual tangential wall thickness exceeds `adjacent_cwt_ratio_limit` $\cdot$ perpendicular radial wall thickness (default threshold: `3.0`), the distorted tangential wall is set to **NA** (and vice versa for radial walls).

### 5. CWT Quality Assurance Circles {: #5-cwt-quality-assurance-layer-file-lifecycle }

To check the cell wall thickness measurements visually, ROXAS AI shows where and how the walls of a sample of cells were measured:

- **What is shown**: on every 25th measured cell by default (**CWT circles** in [Settings](../user_guide/settings.md)), circles mark the measured walls. Green (lime) circles are included in the results, red circles were excluded by one of the filters above.
- **Tooltips**: hovering over a circle shows the `Cell ID`, the `Sector` (Pith/Bark/Left/Right), the `Thickness` ($\mu\text{m}$), the `Status` (`included`/`excluded`) and the `Exclusion Reason`.
- **Where it is kept**: measuring (9A or 9B) creates the `<sample>.cwt_circles` layer and the file `<sample>.cwt.json`. 9A keeps them with the open image until you save it (8); 9B writes the file directly.
- **When it is shown**: when an image is opened, its circles are shown if CWT circles are enabled in Settings. They are hidden while you edit cells (5) or rings (6) and shown again afterwards.
- **After changes**: measuring again (9A) recalculates the circles. If the cells change after measuring, the circles are kept but marked out of date until you measure again.

---

## Mork's Index (`RTSR`) and Circular Ratio (`CTSR`, Figure 5)

Mork's index distinguishes earlywood from latewood tracheids based on the ratio between tangential cell wall thickness and radial lumen diameter (Denne 1989):

![Mork's Index Scheme](../assets/reference/mork_index.png){ width="450" }

*Figure 5: Definition of Mork's index based on tangential cell wall thickness and radial lumen diameter.*

Mathematically, Mork's radial thickness-to-span ratio (`RTSR`) is defined as:

$$ \text{RTSR} = \frac{4 \cdot \text{CWTTAN}}{\text{DRAD}} = \frac{2 \cdot (\text{CWTPI} + \text{CWTBA})}{\text{DRAD}} $$

A conifer tracheid is classified as latewood when `RTSR` $\ge 1$ (i.e., when twice the double tangential cell wall thickness equals or exceeds the radial lumen diameter).

Similarly, the circular thickness-to-span ratio (`CTSR`) relates overall wall thickness to the diameter of an area-equivalent circle ($d_{\text{circ}} = 2\sqrt{\text{LA}/\pi}$):

$$ \text{CTSR} = \frac{4 \cdot \text{CWTALL}}{2\sqrt{\text{LA} / \pi}} $$

---

## Cell Wall Reinforcement Index (`TB2`, Figure 6)

The cell wall reinforcement index estimates conduit resistance against cell wall collapse (implosion) induced by negative xylem pressure (Hacke et al. 2001):

![Cell Wall Reinforcement Scheme](../assets/reference/cell_wall_reinforcement.png){ width="450" }

*Figure 6: Definition of the cell wall reinforcement index $(t/b)^2$.*

The index evaluates the double wall thickness ($t = 2 \cdot \text{CWT}$) relative to the internal lumen span ($b = \text{Diameter}$) independently for radial and tangential orientations:

$$ (t/b)_{\text{rad}}^2 = \left( \frac{2 \cdot \text{CWTRAD}}{\text{DRAD}} \right)^2 = \left( \frac{\text{CWTLE} + \text{CWTRI}}{\text{DRAD}} \right)^2 $$

$$ (t/b)_{\text{tan}}^2 = \left( \frac{2 \cdot \text{CWTTAN}}{\text{DTAN}} \right)^2 = \left( \frac{\text{CWTPI} + \text{CWTBA}}{\text{DTAN}} \right)^2 $$

Because mechanical buckling occurs along the weaker orientation, the final index is taken as the minimum:

$$ \text{TB2} = \min\left( (t/b)_{\text{rad}}^2, \, (t/b)_{\text{tan}}^2 \right) $$

---

## Relative Anatomical Density (`RWD`) and Cell Wall Area (`CWA`)

Cell wall area (`CWA`) and relative anatomical density (`RWD`) quantify the proportion of wood volume occupied by cell wall material:

- **Cell Wall Area (`CWA`, $\mu\text{m}^2$):** Area of the cell wall envelope surrounding the lumen: $\text{CWA} = \text{CA} - \text{LA}$, where `CA` is total cross-sectional cell area (lumen plus cell wall) and `LA` is lumen area. `CWA` is computed only when all four base wall measurements (`CWTPI`, `CWTBA`, `CWTLE`, `CWTRI`) are valid and `CA` > `LA`.
- **Relative Anatomical Density (`RWD`, ratio $[0, 1]$):** Fractional cell wall volume: $\text{RWD} = \frac{\text{CWA}}{\text{CA}} = \frac{\text{CWA}}{\text{CWA} + \text{LA}}$.

---

## Relative Radial Position in Ring (`RRADDISTR`)

`RRADDISTR` defines the relative positioning of each cell along the radial formation trajectory within its annual growth ring:

$$ \text{RRADDISTR} = 100 \cdot \frac{d_{\text{top}}}{d_{\text{top}} + d_{\text{bot}}} $$

Where:

- $d_{\text{top}}$ (`RADDISTR`): Distance ($\mu\text{m}$) from the proximal (pith-side / upper) ring boundary to the cell centroid along the local radial trajectory.
- $d_{\text{bot}}$: Distance ($\mu\text{m}$) from the cell centroid to the distal (bark-side / lower) ring boundary along the local radial trajectory.
- Local ring width is the total distance between proximal and distal boundaries passing through the cell centroid along the radial trajectory ($d_{\text{top}} + d_{\text{bot}}$).
- Values range from $0.00\%$ (cell centered directly on the proximal ring boundary) to $100.00\%$ (cell centered on the distal ring boundary).

### Accounting for Ring Boundary Inclination

In wood cross-sections, annual ring boundaries are rarely strictly horizontal. ROXAS AI accounts for boundary inclination:

1. **Vertical Distances:** First, the vertical distances along the pixel column of the cell centroid from the proximal ($d_{\text{top, vert}}$) and distal ($d_{\text{bot, vert}}$) ring boundaries are determined from the rasterized ring boundary polygons.
2. **Handling Differing Boundary Inclination Angles:** If the proximal (top) boundary and distal (bottom) boundary have different inclination angles ($\theta_{\text{top}}$ and $\theta_{\text{bot}}$), ROXAS AI calculates the mean inclination angle for the cell: $\theta_{\text{avg}} = \frac{\theta_{\text{top}} + \theta_{\text{bot}}}{2}$.
3. **Angled Distance Correction:** The radial distances orthogonal to the local ring orientation are then obtained by projecting the vertical distances along the mean inclination: $d_{\text{top}} = d_{\text{top, vert}} \cdot \cos(\theta_{\text{avg}})$ and $d_{\text{bot}} = d_{\text{bot, vert}} \cdot \cos(\theta_{\text{avg}})$. This ensures that both absolute radial distance (`RADDISTR` = $d_{\text{top}}$) and relative radial position (`RRADDISTR`) remain geometrically accurate even across tapered, wedging, or non-parallel tree rings.

---

## References

- **Carlquist 2001**: Carlquist, S. (2001). *Comparative Wood Anatomy: Systematic, Ecological, and Evolutionary Aspects of Dicotyledon Wood*. Springer-Verlag.
- **Denne 1989**: Denne, M. P. (1989). Definition of latewood according to Mork (1928). *IAWA Bulletin*, 10:59–62.
- **Hacke et al. 2001**: Hacke, U. G., Sperry, J. S., Pockman, W. T., Davis, S. D., & McCulloh, K. A. (2001). Trends in wood density and structure are linked to prevention of xylem cavitation by negative pressure. *Oecologia*, 126(4), 457–461.
- **Kolb & Sperry 1999**: Kolb, K. J., & Sperry, J. S. (1999). Differences in drought adaptation between subspecies of sagebrush: *Artemisia tridentata*. *Ecology*, 80(7), 2373–2384.
- **Lewis & Boose 1995**: Lewis, A. M., & Boose, E. R. (1995). Estimating volume flow rates through xylem conduits. *American Journal of Botany*, 82(9), 1112–1116.
- **Nonweiler 1975**: Nonweiler, T. R. F. (1975). *Computational Mathematics: An Introduction to Numerical Approximation*. Ellis Horwood.
- **Prendin et al. 2017**: Prendin, A. L., Petit, G., Carrer, M., Fonti, P., Björklund, J., & von Arx, G. (2017). New research perspectives from a novel approach to quantify tracheid wall thickness. *Tree Physiology*, 37(7), 976–983. https://doi.org/10.1093/treephys/tpx037
- **Tyree & Zimmermann 2002**: Tyree, M. T., & Zimmermann, M. H. (2002). *Xylem Structure and the Ascent of Sap*. Springer-Verlag.
