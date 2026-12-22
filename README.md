# Earthquake Building-Damage Mapping from Satellite Image Pairs (Kahramanmaraş 2023)

COMP 4360 Digital Image Processing — final project. Binary change detection of damaged buildings on
pre/post-event very-high-resolution images, combining a classical DIP pipeline with deep learning and
measuring what the classical steps contribute.

## Data
- **KATE-CD** (Nayir et al., 2025; CC0 1.0) — 486 pre/post pairs, 512×512 px, 0.3–0.5 m, seven cities,
  official split 404 / 44 / 38. <https://huggingface.co/datasets/CSCRS/kate-cd>
- **Maxar Open Data**, event *Kahramanmaras-turkey-earthquake-23* — raw pre/post scenes for the
  real-world (unlabelled) deployment study.

Published baselines on KATE-CD (pixel level, damaged class): ResNet-CD F1 29.45 / IoU 19.75,
effSAM-CD F1 32.44 / IoU 22.82, SAM-CD F1 35.55 / IoU 25.07.

## Setup
```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .
python -m quakecd.data.hf_download
python scripts/eda.py
pytest
```

## Report
```
python scripts/make_report_tables.py     # every number and table in the paper, from runs/
cd report && tectonic -X compile main.tex  # or latexmk -pdf main.tex
```
The command writes `main.pdf`; the final version is kept as `report/report.pdf`.
`report/tables/numbers.tex` holds the numbers quoted in the text as LaTeX macros, so re-running
experiments and the script updates the report without hand-copying.

## Explainability (RQ4)
```
python -m quakecd.eval.xai          # ~2 min on GPU; writes runs/xai/ and report/figures/xai_*.png
```
Grad-CAM on the fused bi-temporal features (strides 8/16/32), its rank correlation with each DIP change
channel, gradient x input and channel occlusion on the hybrid arm's DIP branch, and the agreement of
these channel rankings with the Random-Forest importance.

## Pretrained models
Checkpoints (~100 MB each) are too large for git and are attached to the GitHub release `models-v1`.
The demo models (deep and hybrid arm, and the deep arm trained on whole 512 px tiles without
radiometric alignment; seed 0 each) download into `runs/` with:
```
gh auth login                      # once
python scripts/download_models.py  # or one of: deep, hybrid, deep_512_noalign, islahiye
```
The same command also downloads the Islahiye scene of the demo (~85 MB, JPEG-compressed) into
`data/realworld/islahiye/`. Images: Maxar Open Data (CC BY-NC 4.0); grading: Copernicus EMS EMSR648,
© European Union, 2023.
Metrics, per-image scores and configs of every run (all arms, all seeds, ablations) are tracked in
`runs/`, so the report tables can be rebuilt without training: `python scripts/make_report_tables.py`.

## Interactive demo
```
python -m quakecd.data.hf_download   # KATE-CD, once
python scripts/download_models.py    # or train them yourself
python app/gradio_app.py             # http://127.0.0.1:7860
```
Three tabs: KATE-CD test pairs (deep vs hybrid, alignment on/off, TP/FP/FN map, scores, DIP feature maps),
your own pre/post pair (any size, sliding-window inference with local co-registration), and the Islahiye
Maxar scene next to the Copernicus grading (shown once the scene is downloaded with the command above).
Python API used by the demo and the scene study: `quakecd.predict.load_run` / `predict`.

## Real-world study (unlabelled Maxar scene, Copernicus validation)
```
python -m quakecd.realworld.maxar --name islahiye --bbox 36.606 36.982 36.656 37.046 \
    --pre-id 10300100E0287700 --post-id 1040010082698700          # COG windows only, ~8 min
python -m quakecd.realworld.scene_infer --scene islahiye --run runs/deep/seed0
python -m quakecd.realworld.validate --scene islahiye --experiment deep \
    --cems data/external/cems_emsr648/EMSR648_AOI10_GRA_MONIT02_r1_RTP01_v1
python -m quakecd.realworld.figures --scene islahiye --experiment deep   # figures + map.html
```
The Copernicus EMS EMSR648 AOI10 (Islahiye) grading vectors are downloaded from
<https://mapping.emergency.copernicus.eu/activations/EMSR648> into `data/external/cems_emsr648/`
(`EMSR648_AOI10_GRA_MONIT02_r1_RTP01_v1_vector.zip`, unzipped into a folder of the same name).

## Layout
| path | content |
|---|---|
| `src/quakecd/data` | download, loading (`io.Pair` contract), datasets, tiling |
| `src/quakecd/dip` | step 1 alignment, step 2 denoising + shadows, step 3 change features, step 4 classical maps |
| `src/quakecd/models` | Siamese U-Net, DIP-prior branch (hybrid), superpixel Random Forest |
| `src/quakecd/eval` | metrics (pixel, tile, object), Grad-CAM, result aggregation |
| `src/quakecd/realworld` | Maxar STAC access, scene registration, sliding-window inference |
| `configs/` | one YAML per experiment |
| `scripts/` | EDA, figures, report tables, training queue, downloads |
| `app/` | Gradio demo |
| `runs/` | config, metrics and per-image scores of every run |
| `report/` | paper-style report (LaTeX source and PDF) |

## Reproducibility
Fixed seeds and one command per experiment. Configs and scores of every run are in `runs/`; the data,
model weights and prediction arrays are not committed and are downloaded or regenerated by the commands above.
