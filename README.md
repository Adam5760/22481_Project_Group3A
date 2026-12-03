# 22481_Project_Group3A
Group project in course 22481 Medical Imaging (DTU). We investigate phantom A3, a box of agarose gel with unknown objects, using ultrasound (US), CT, X-ray and MRI. Python is used for all quantitative measurements: reproducible ROIs, dimensions, signal, noise, contrast and edge sharpness, compared across the four modalities.

**Group members:** Adam Klovborg, Emil Günther, Rasmus Kleffel

## Table of contents

- [The phantom](#the-phantom)
- [Repository structure](#repository-structure)
  - [Notebooks](#notebooks)
  - [Shared functions (`src/`)](#shared-functions-src)
  - [Results and figures](#results-and-figures)
- [Setup](#setup)
- [Running the analysis](#running-the-analysis)
- [Reproducibility](#reproducibility)
- [Main results](#main-results)
- [Working conventions](#working-conventions)
- [Commit guide](#commit-guide)

## The phantom

Phantom A3 is a plastic box filled with 2.5 % agarose gel (with NaCl and sodium azide). It contains:

| MRI object | Role | Seen in |
|---|---|---|
| Object 1 | Tooth | CT, MRI, US, X-ray |
| Object 2 | Caper berry | MRI, US |
| Object 4 | Mushroom | MRI |
| Object 3 | Cucumber (orientation marker, bottom corner) | MRI |
| Objects 5–7 | Three hydrogel balls (reference material) | MRI |

The objects are numbered as found in the MRI notebook. For the MRI scan, a fish-oil capsule was placed in front of the phantom, outside the box.


## Repository structure

```
22481_Project_Group3A/
├── data/
│   ├── raw/            # Original DICOM data (CT, MRI, US, XRay). Never edited.
│   └── processed/      # Data made by our code (can be recreated).
├── notebooks/          # The analysis, one notebook per modality + comparison
├── src/                # Functions shared by the notebooks
├── results/            # Tables (CSV) and settings (JSON) saved by the notebooks
├── images/             # Figures saved by the notebooks
│   ├── cmp/            # One image per object and modality, for the comparison
│   ├── us_images/      # Ultrasound figures
│   └── mri_edge_profile/
├── environment.yml     # Conda environment
└── README.md
```

### Notebooks

Run them in this order: `06_comparison` reads the results the others save.

| Notebook | Content |
|---|---|
| `01_exploration.ipynb` | Overview of the raw files: modalities, formats, DICOM headers |
| `02_ct_analysis.ipynb` | Helical CT: locating A3, tooth segmentation, volume and dimensions, HU in ROIs, noise, SNR, CNR, edge width, coronal slice for the X-ray comparison |
| `03_mri_analysis.ipynb` | 3D T1w and T2w: segmentation of all 7 objects, sizes, volumes, 3D renders, signal relative to the gel, signal distributions, SNR, CNR, edge widths, gel uniformity |
| `04_xray_analysis.ipynb` | Planar X-ray: tooth segmentation and bounding box, ROIs, SNR, CNR, edge sharpness (LSF FWHM) |
| `05_us_analysis.ipynb` | Six B-mode images: cropping, size of unknown 2, ROIs, SNR, CNR, edge widths along the depth and sideways, artefacts (reverberation, shadowing) |
| `06_comparison.ipynb` | All modalities together: object roles, visibility (CNR matrix), dimensions, SNR, sampling and sharpness, summary per object |

All modality notebooks follow the same structure: **0** setup and data → **1** locating phantom A3 → **2** geometry → **3** internal structure → **4** contrast and image quality → **5** key numbers → figures for the comparison.

### Shared functions (`src/`)

| Module | Content |
|---|---|
| `data_io.py` | Loading DICOM images and series (sorted by position, spacing in mm), metadata, saving tables and figures |
| `measure.py` | Distances, line profiles (2D/3D), edge width, ROI statistics and stability, principal extents, HU statistics |
| `segment.py` | Largest region, region at a seed point, closing and filling cavities |
| `viewers.py` | Showing images with axes in mm, outlines, three-view figures, the interactive 3-plane viewer |

Functions marked *From / Inspired by … Lesson 9 Image Analysis Toolbox* are based on the course toolbox. All functions have NumPy-style docstrings.

### Results and figures

Each notebook saves its numbers to `results/` with a prefix per modality (`ct_`, `mri_`, `xray_`, `us_`, `cmp_` for the comparison):

- `*_key_numbers.csv` – the numbers used in the report and in `06_comparison`.
- `*_settings.json` – every choice made in the notebook (crop, thresholds, ROI positions, lines, seeds).
- `cmp_*.csv` – the comparison tables (visibility, SNR, sharpness, sizes, summary).

Figures are saved to `images/` with the same prefixes.

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Adam5760/22481_Project_Group3A.git
cd 22481_Project_Group3A
```

The raw data (about 400 MB) is included in `data/raw/`.

### 2. Create the conda environment

```bash
conda env create -f environment.yml
conda activate env_22481
python -m ipykernel install --user --name env_22481 --display-name "env_22481"
```

The last line registers the environment as a Jupyter kernel. If packages are added later, update with:

```bash
conda env update -f environment.yml --prune
```

## Running the analysis

**In VS Code or Jupyter:** open a notebook, choose the `env_22481` kernel and *Run All*, in the order 02 → 06.


The distance tool in `05_us_analysis` (section 2) is interactive and needs `%matplotlib widget` (package `ipympl`). It is not needed for any saved result.

## Reproducibility

Visual inspection (Weasis and the notebook viewers) was used to decide *where* to measure. Every number comes from code:

- **Fixed ROIs:** all ROIs are set in one cell per notebook as fixed voxel/pixel coordinates (centre and half-size, or `(x, y, w, h)` in US), and drawn on the image.
- **Stability test:** each ROI is moved a few voxels/pixels; the range of the mean shows how much the result depends on the exact position.
- **Settings files:** all positions, thresholds and seeds are saved to `results/*_settings.json`.
- **Units in mm:** pixel and voxel spacing come from the DICOM headers; slice spacing is calculated from the slice positions, not `SliceThickness`.
- **Same definitions in all modalities:** noise $\sigma_N$ = SD in a gel ROI, SNR = $S_{gel}/\sigma_N$, CNR = $|S_A - S_{gel}|/\sigma_N$. CT uses $HU + 1000$ for the SNR (gel ≈ 0 HU); US uses the SD of both ROIs for CNR, because speckle dominates.

## Main results

**Visibility: CNR of each object against the gel** (`results/cmp_visibility.csv`)

| Object | CT | MRI T1w | MRI T2w | US | X-ray |
|---|---|---|---|---|---|
| Unknown 1 (tooth) | 358 | 41 | 33 | 2.5 | 9.7 |
| Unknown 2 | – | 20 | 60 | 3.3 | - |
| Unknown 3 | – | 7.6 | 29 | - | - |
| Cucumber | – | 0.7 | 108 | - | - |
| Hydrogel balls | – | 4.5 | 121 | - | - |

**Sharpness and sampling** (`results/cmp_edge_widths.csv`, `cmp_sampling.csv`)

| Modality | Pixel/voxel (mm) | Edge width (mm) |
|---|---|---|
| US, along the depth | 0.061 | 0.31 |
| X-ray (LSF FWHM) | 0.139 | 0.48 |
| US, sideways | 0.061 | 0.57 |
| MRI T1w, in-plane | 0.27 | 0.98 |
| CT, in-plane / across slices | 0.59 / 0.62 | 1.26 / 1.46 |
| MRI T2w, in-plane / across slices | 0.55 / 0.60 | 1.56 / 1.71 |

**Gel SNR:** CT 182, MRI T1w 41, MRI T2w 34, X-ray 23 (US: speckle SNR ≈ 3).

**Tooth size**, CT vs MRI (sorted extents): 50.0 × 43.9 × 19.9 mm vs 48.7 × 43.2 × 19.1 mm.

In short: CT shows the dense tooth far more clearly than any other modality but not the water-rich objects; MRI T2w is the only modality that separates every object from the gel; US gives the finest edges but low CNR because of speckle; X-ray shows only the tooth, as a projection.

## Working conventions

- Do not modify files in `data/raw/`.
- Keep track of pixel/voxel spacing, so all measurements are in mm.
- Save report numbers to `results/` and figures to `images/` from code, so they can be reproduced.
- Pull before you start working, and commit with short, clear messages (see the [commit guide](#commit-guide)).
- After running the notebooks, commit the changed `results/` and `images/` files (do not *Discard* them in VS Code).

## Commit guide

Start each commit message with a prefix that says what kind of change it is, followed by a short description.

| Prefix | Use when you… |
|---|---|
| `Add:` | add something new (file, function, notebook, figure) |
| `Update:` | change or extend something that already exists |
| `Fix:` | correct a bug or a wrong result |
| `Remove:` | delete files or code |
| `Refactor:` | restructure code without changing what it does |
| `Docs:` | change README, comments or docstrings |
| `Results:` | add or update output tables or report figures |
