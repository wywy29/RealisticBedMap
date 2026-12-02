<p align="center"><img src="figures/gator_glaciology_logo.png" width="150" alt="Gator Glaciology Lab logo"></p>

# 🧊 RealisticBedMap

*Adding realistic small-scale roughness to Antarctic bed maps with a neural network* 🤖🏔️

> **Status: GLY4930 final project, Gator Glaciology Lab, University of Florida (December 2026).** The 250 m and 10 m beds are made and checked against radar.

![DEMOGORGN vs this study, 3D](figures/class_figure.png)
*The same 20 × 20 km of bed under Pine Island Glacier: a DEMOGORGN realization (500 m, left) and this project's 10 m bed made from it (right), with 2 × 2 km close-ups below. Overall slope removed; heights exaggerated so the bumps are visible.*

---

## 🎯 Overview

Ice-penetrating radar measures the bed under the Antarctic ice sheet only along flight lines, often kilometres apart. Bed maps fill the gaps between them: **BedMachine** smoothly, and **DEMOGORGN** with many random, data-consistent realizations, both at 500 m pixels. A 500 m map can't show bumps narrower than about 1 km.

Those small bumps matter for many uses of bed maps. Possible use cases include:
- **Radar clutter simulation:** small bumps scatter radar energy back as clutter, echoes from beside the aircraft that can be mistaken for real features.
- **Ice-flow modelling:** bed roughness controls basal drag, and so how fast ice slides.
- **Subglacial hydrology:** small bumps decide where meltwater flows and pools.

All of these need beds with realistic sub-kilometre roughness, even where nobody has measured it.

This project:

1. **Super-resolves DEMOGORGN from 500 m to 250 m** with a neural network ([DeepBedMap](https://github.com/weiji14/deepbedmap); Leong & Horgan, 2020) retrained for realism. Its roughness is matched to IceBridge radar, and its texture to real glacier-carved seafloor.
2. **Extends the beds to 10 m** by adding fine bumps whose roughness follows the trend measured by radar along flight lines.

## 📍 Study area

**Pine Island Glacier** (74–78°S, 85–105°W), one of the fastest-flowing and fastest-changing glaciers in West Antarctica. The model was also tested on the **Getz Ice Shelf** region (73.5–77°S, 114–136°W). The 10 m beds cover a 20 × 20 km box on fast-flowing Pine Island ice.

![Study area map](figures/location_map.png)
*Pine Island Glacier. Red box: the 20 × 20 km area of the 10 m beds. Black line: grounding line (BedMachine), where the ice starts to float. Inset: location in Antarctica.*

## ⚙️ How it works

```mermaid
flowchart LR
    A["DEMOGORGN<br/>10 realizations, 500 m"] --> B["Retrained neural network<br/>(DeepBedMap)"]
    S["Inputs: REMA surface,<br/>ice velocity, accumulation"] --> B
    B --> C["Our bed, 250 m"]
    C --> D["Add fine bumps<br/>sized by radar roughness"]
    D --> E["Our bed, 10 m"]
```

- **Large-scale shape stays DEMOGORGN's.** Every 1 km square of the output averages to the same height as DEMOGORGN. Near radar lines, where all realizations agree, DEMOGORGN's 500 m detail is also kept. The network only adds the bumps DEMOGORGN can't show.
- **Training for realism.** The network was first fine-tuned on Pine Island IceBridge radar, then retrained so that:
  - its roughness at each bump size (4.5 km down to 0.5 km) matches the radar;
  - two "judge" networks can't tell its texture from real seafloor that was once under glaciers (GMRT multibeam, Pine Island Bay and the Getz troughs);
  - its mix of flat ground and steep features matches the seafloor's.

  It trains on 118 × 118 km windows and grades only the central 36 km, so training sees exactly what the final maps contain.
- **10 m detail.** The radar picks are about 15 m apart along each flight line. Cutting the lines into pieces from 80 m to 5 km and measuring how bumpy each length is gives a power law (Hurst exponent *H*). Random detail with that roughness is added below 500 m, in boxes of your choice.

## 📊 Results

**Realism at 250 m.** Roughness of 0.5–1 km bumps as a % of the radar-measured bed (100% = as rough as the real bed):

| | BedMachine | DEMOGORGN | **This study** |
|---|---|---|---|
| Pine Island | 4% | 67% | **111%** |
| Getz (not used in training) | 4% | 48% | **130%** |

![Roughness spectrum, Pine Island](figures/fig3_spectrum_pig.png)
*Amount of bumps of each width near IceBridge lines, Pine Island. Our bed (solid red) follows the radar (black) down to 0.5 km; DEMOGORGN (blue) drops off below about 1 km, its pixel limit; BedMachine (orange) is far smoother. Dashed lines are earlier versions of the model.*

![Roughness percent](figures/fig4_roughness_percent.png)
*Bump size as a % of the radar bed for 0.5–1 km (hatched) and 1–4.5 km (solid) bumps, for every version of the model.*

**Roughness below 250 m (from radar).** At Pine Island (37,760 km of flight line), roughness follows one power law from 150 m to 2 km, with *H* = 0.90; at Getz, *H* = 0.97. A second method (the slope of the roughness spectrum) agrees: 2.85 vs the predicted 2*H* + 1 = 2.79.

![Fine roughness, Pine Island](figures/fine_roughness_pig.png)

**Validation of the 10 m beds.** Ten 10 m realizations of a 20 × 20 km box on fast-flowing Pine Island ice follow the radar's roughness trend from 5 km down to 40 m. The same bed simply interpolated to 10 m is about 25 times too smooth at the smallest scale.

![Ten 10 m realizations](figures/realizations_10m_pig.png)
*All ten 10 m realizations of the same 20 × 20 km box. They share the same large hills and valleys, which the radar and DEMOGORGN pin down, but differ in the details between radar lines. The spread between them shows the uncertainty.*

![Bump height vs section length](figures/fig5_rms_vs_length_pig.png)
*Typical bump height in bed sections of each length, from 5 km down to 40 m. Our 10 m bed (solid red) follows the radar (black) and its trend below the radar's resolution; DEMOGORGN, BedMachine and our 250 m bed are far too flat over short distances.*

**Known limitations**
- Slightly too rough at the smallest 250 m scales, especially at Getz (130%).
- Bumps are spread evenly, rather than as flat areas between sharp ridges like real glacier beds.
- Below about 100 m the radar can't check roughness, so the 10 m detail extends the measured trend. Its bumps are random in shape, with no flow alignment.

---

## 💻 Installation

Clone the repository:

```bash
git clone https://github.com/wywy29/RealisticBedMap.git
cd RealisticBedMap
```

Python 3.11+. With conda:

```bash
conda env create -f environment.yml
conda activate realisticbedmap
```

or with pip: `pip install -r requirements.txt`.

A GPU is strongly recommended for training. The fine-tuning step ran on a Google Colab T4, and the realism training on an NVIDIA RTX 5070 Ti. For new NVIDIA cards, install PyTorch from [pytorch.org](https://pytorch.org) with the matching CUDA build.

## 🗂️ Data

Download these into the project folder (none are included in this repository):

| Data | Where to get it | Put it in |
|---|---|---|
| DEMOGORGN realizations | [source.coop/englacial/demogorgn](https://source.coop/englacial/demogorgn) ([access scripts on GitHub](https://github.com/GatorGlaciology/DEMOGORGN-Antarctica)). Downloaded automatically by `get_demogorgn.py` and `get_demogorgn_realizations.py` | (created) |
| BedMachine Antarctica v4 | [NSIDC-0756, version 4](https://nsidc.org/data/nsidc-0756/versions/4) | `raw/NSIDC-0756_4-…/` |
| MEaSUREs ice velocity | [NSIDC-0484](https://nsidc.org/data/nsidc-0484) | `raw/NSIDC-0484_2-…/` |
| REMA 100 m mosaic v2.0 | [Polar Geospatial Center](https://www.pgc.umn.edu/data/rema/) | `raw/rema_mosaic_100m_v2.0_filled_cop30_dem.tif` |
| IceBridge MCoRDS bed picks (IRMCR2) | [NSIDC IRMCR2](https://nsidc.org/data/irmcr2): in [Earthdata Search](https://search.earthdata.nasa.gov), draw a box over each study area (Pine Island 74–78°S, 85–105°W; Getz 73.5–77°S, 114–136°W) and download every .csv file it finds | `icebridge_pig/`, `icebridge_getz/` |
| Snow accumulation | AMSR-based map, as used by DeepBedMap | `amsr_accumulation_map.txt` |
| Seafloor (realism reference) | [GMRT MapTool](https://www.gmrt.org/GMRTMapTool/), "topo-mask" grids of Pine Island Bay and the Getz troughs | `realbeds/pine_island_bay.tif`, `realbeds/getz_troughs.tif` |
| Pretrained DeepBedMap weights | [Zenodo 4054246](https://doi.org/10.5281/zenodo.4054246) | `srgan_generator_model_weights.npz` |

## 🚀 Usage

Run the scripts in this order from the project folder. Each one's header lists exactly what it needs and makes.

**Quick start (skip training):** the trained model `realism_v6.pt` and the radar roughness trend `fine_roughness.json` are included in this repository. Do step 1, then go straight to steps 3–5.

**1. Prepare the data**
```bash
python get_demogorgn.py               # DEMOGORGN mean/std for both regions
python get_demogorgn_realizations.py  # 10 individual realizations -> demogorgn_real/
python crop_inputs.py                 # REMA, velocity, BedMachine on the same grid -> cropped/
python grid_radar.py                  # IceBridge radar onto the 250 m grid -> cropped/
python build_tiles.py                 # model inputs and training tiles -> tiles/
python prep_realism.py                # seafloor patches + realizations for training -> tiles/
```
**Then copy the `.npz` files from `tiles/` into the project folder**, because the training and map-making scripts read them from there:
```bash
cp tiles/*.npz .        # Windows PowerShell: copy tiles\*.npz .
```

**2. Train**
```bash
python train_deepbedmap.py    # fine-tune on Pine Island radar -> finetuned_deepbedmap.pt
python measure_targets.py     # radar roughness targets -> roughness_targets.json
python train_realism_v5.py    # realism training, full-context windows -> realism_v5.pt
python train_realism_v6.py    # + DEMOGORGN 500 m detail, shape judge, slope rule -> realism_v6.pt
```

**3. Make the 250 m beds**
```bash
python make_realizations.py realism_v6.pt   # 10 beds per region at 250 m -> realizations_v6/
```

**4. Make the 10 m beds**
```bash
python measure_fine_roughness.py             # radar roughness vs piece length -> fine_roughness.json
python make_fine_bed.py res=10               # 20 x 20 km box at 10 m, all realizations -> fine_beds/
python make_fine_bed.py res=10 lat=-75.29 lon=-98.64 size=20   # or choose your own box
```
The 10 m beds are GeoTIFFs in Antarctic polar stereographic (EPSG:3031), in metres, with the same height reference as DEMOGORGN, so they can be used anywhere DEMOGORGN is, for example in the [englacial radar-sounder-simulator](https://github.com/englacial/radar-sounder-simulator).

**5. Make the figures** (after steps 3 and 4)
```bash
python make_figures.py          # spectra, bar chart, profiles, 3D views, 10 m check -> figures/
python make_figures.py fine     # only the 10 m check figure (fig5), fast
python make_class_figure.py     # DEMOGORGN vs our 10 m bed in 3D -> figures/class_figure.png
python make_location_map.py     # study-area map with grounding line -> figures/location_map.png
python make_realizations_figure.py   # all 10 m realizations side by side -> figures/realizations_10m_pig.png
```

## 📁 Files in this repository

| File | What it does |
|---|---|
| `README.md` | This page |
| `LICENSE` | MIT license |
| `environment.yml`, `requirements.txt` | Python packages needed (conda or pip) |
| `.gitignore` | Tells Git to skip large data folders and temporary files |
| `realism_v6.pt` | The trained neural network (final version), used by `make_realizations.py` |
| `fine_roughness.json` | Radar roughness trend below 250 m, used by `make_fine_bed.py` |
| `figures/` | Figures shown in this README, and the lab logo |
| **Shared code** | |
| `deepbedmap_torch.py` | DeepBedMap rebuilt in PyTorch; loads the original authors' weights |
| `roughness.py` | Roughness measures (power spectra) shared by training and figures |
| `match500.py` | Pulls the network's output back onto DEMOGORGN's 1 km and 500 m heights |
| **1. Data preparation** | |
| `get_demogorgn.py` | Downloads the DEMOGORGN mean and spread for both regions |
| `get_demogorgn_realizations.py` | Downloads 10 individual DEMOGORGN realizations |
| `crop_inputs.py` | Crops REMA, ice velocity and BedMachine onto the same grid |
| `grid_radar.py` | Puts the IceBridge radar bed picks onto the 250 m grid |
| `build_tiles.py` | Builds the network's input and training tiles |
| `prep_realism.py` | Prepares seafloor patches and realizations for realism training |
| **2. Training** | |
| `train_deepbedmap.py` | Fine-tunes DeepBedMap on Pine Island radar |
| `measure_targets.py` | Measures the radar's roughness, the training target |
| `train_realism_v5.py` | Realism training on full-context 118 km windows |
| `train_realism_v6.py` | Final training: adds DEMOGORGN 500 m matching, a shape judge and a slope rule |
| **3. Beds** | |
| `make_realizations.py` | Runs the trained network on DEMOGORGN to make 10 beds per region at 250 m |
| `measure_fine_roughness.py` | Measures radar roughness vs section length (the trend used for 10 m detail) |
| `make_fine_bed.py` | Adds bumps smaller than 500 m to make 10 m beds in a chosen box |
| **4. Figures** | |
| `make_figures.py` | Roughness spectra, % bar chart, flight-line profiles, 3D views, 10 m check |
| `make_class_figure.py` | 3D comparison of DEMOGORGN and our 10 m bed, with close-ups |
| `make_location_map.py` | Study-area map with grounding line and inset |
| `make_realizations_figure.py` | All ten 10 m realizations side by side |

## Acknowledgements

Methods:
- **DeepBedMap:** Leong, W. J. & Horgan, H. J. (2020). DeepBedMap: a deep neural network for resolving the bed topography of Antarctica. *The Cryosphere*, 14, 3687–3705. [Code](https://github.com/weiji14/deepbedmap), [weights (Zenodo 4054246)](https://doi.org/10.5281/zenodo.4054246)
- **DEMOGORGN:** a 100-member ensemble of geostatistical simulations of Antarctic bed topography, conditioned on radar and kept mass-conserving in fast-flowing regions by a geostatistical Markov chain Monte Carlo inversion. Gator Glaciology Lab (MacKie et al.). [Data](https://source.coop/englacial/demogorgn), [GitHub](https://github.com/GatorGlaciology/DEMOGORGN-Antarctica)

Data:
- **BedMachine Antarctica:** Morlighem, M. et al. (2020). *Nature Geoscience*, 13, 132–137. Data: Morlighem, M. (2025). MEaSUREs BedMachine Antarctica, Version 4. NSIDC. [doi:10.5067/POJQI54A45HX](https://doi.org/10.5067/POJQI54A45HX)
- **IceBridge MCoRDS radar bed picks:** Paden, J. et al., NASA National Snow and Ice Data Center. [IRMCR2](https://nsidc.org/data/irmcr2)
- **REMA surface elevation:** Howat, I. M. et al. (2019). *The Cryosphere*, 13, 665–674. [Polar Geospatial Center](https://www.pgc.umn.edu/data/rema/)
- **MEaSUREs ice velocity:** Rignot, E. et al., NASA NSIDC. [NSIDC-0484](https://nsidc.org/data/nsidc-0484)
- **Seafloor bathymetry:** Global Multi-Resolution Topography (GMRT). [GMRT MapTool](https://www.gmrt.org/GMRTMapTool/)
- **Snow accumulation:** AMSR-based map, as used by DeepBedMap.
