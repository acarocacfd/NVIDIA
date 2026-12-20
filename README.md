# RackLab 3D | Physics-AI for data-center cooling

A reproducible research prototype inspired by NVIDIA PhysicsNeMo's data-center CFD example. It combines geometry-aware voxelization, a compact 3D U-Net surrogate, a train-only baseline, and scientific 3D rendering from NVIDIA/Wistron CFD samples.

**Author:** Alejandro Caroca Carvajal (project handoff)

> Research prototype, not a certified CFD solver or production digital twin. The official-data track uses supervised learning in PyTorch; it is inspired by PhysicsNeMo rather than a call to NVIDIA's original training recipe/checkpoint. A separate notebook explores a simplified conservative physics-informed surrogate.

## Visual tour

These three visuals are included as **reduced-lab exploratory results**. They are intentionally separate from the official NVIDIA/Wistron data track: they show the project's visual language and physics-informed notebook, not a benchmark of the official pipeline.

![Reduced lab: FVM reference, baseline and physics-informed surrogate](docs/assets/reduced-lab-comparison.webp)

![Reduced lab: temperature, velocity and pseudopressure](docs/assets/reduced-lab-solver.webp)

![Reduced lab: error map and speed comparison](docs/assets/reduced-lab-speed-comparison.webp)

The gallery shows rack obstacles, thermal fields, velocity vectors and surrogate comparisons. Official-dataset fields remain in their stored scale unless an affine conversion has been independently verified.

## Verification record

Last local verification: **20 December 2026, Windows, Python 3.12**.

```text
python -m unittest discover -s tests -v
Ran 9 tests in 37.205s — OK (skipped=1)
Torch forward/train/inference test: passed
VTK extensionless VTU/VTI test: skipped (VTK not installed in this environment)

python -m racklab demo --out data/demo
Generated data/demo/manifest.json with 8 deterministic analytic cases.
```

The test suite covers geometry/label separation, original validity masks, wall-distance fingerprints, deterministic splits, train-only statistics, arrow sampling, Torch checkpoint/inference, and optional native VTK round-tripping. See [`docs/VALIDATION.md`](docs/VALIDATION.md) and [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md).

## Architecture

```mermaid
flowchart LR
    A[Official VTU point samples] --> B[Explicit VTK reader]
    B --> C[Masked voxelization]
    C --> D[Geometry features: mask, wallDistance, SDF, XYZ]
    C --> E[Targets: T, p, Ux, Uy, Uz]
    D --> F[Compact 3D U-Net]
    E --> F
    F --> G[Validation and held-out test]
    C --> H[Reference VTI and 4K render]
    G --> I[Prediction VTI and 4K render]
    G --> J[Train mean-field baseline]
```

### Two independent experiments

| Track | Data | Model | Physics and interpretation |
|---|---|---|---|
| Official, primary | NVIDIA/Wistron OpenFOAM VTU samples | Geometry-aware 3D U-Net (PyTorch) | Supervised regression; field units as stored, not inferred SI. No unverified PDE losses on normalized data. |
| Reduced lab | Own parametric rack boxes and FVM solver | Data-only and physics-informed 3D U-Nets | Effective resistive flow and upwind energy balance, not Navier–Stokes/RANS. Independent from official dataset. |

## Quick start

Python 3.10–3.12 recommended. On Windows use PowerShell; on Colab use the included notebook. PyTorch is intentionally optional to avoid replacing CUDA builds. Install an architecture-appropriate PyTorch build using the [official PyTorch selector](https://pytorch.org/get-started/locally/) if unavailable.

```bash
python -m pip install -e ".[official,render]"
python -m unittest discover -s tests -v
python -m racklab --help
```

### Offline smoke test

The demo fixture is an analytic synthetic tensor test, **not CFD**; it is only to check the train/evaluate pipeline.

```bash
python -m racklab demo --out data/demo
python -m racklab train --manifest data/demo/manifest.json --out runs/demo --epochs 2 --width 4 --batch 2 --device cpu
```

### T4 experiment: official data, 8 train / 2 validation / 2 test

```bash
python -m racklab prepare --out data/official --shape 128x24x16 --ntrain 8 --nval 2 --ntest 2 --seed 42
python -m racklab train --manifest data/official/manifest.json --out runs/official --epochs 30 --width 16 --batch 2 --device auto
```

The original VTUs observed in the initial Colab experiment were ~180–217 MB per case. Expect approximately 2–3 GB of downloaded files for 12 cases, in the HF cache, plus compact processed arrays. A fixed Hub commit SHA is resolved and recorded in the manifest. Reruns reuse case caches keyed by source revision, file, shape, threshold and schema. No full dataset download, no third-party data in this repository. The default grid is intentionally longitudinally finer than the early 32×24×16 demo, matching the long aisle aspect ratio better.

GPU defaults: two pooling stages, width 16, batch 2, automatic device detection, CUDA AMP FP16 with FP32 loss, gradient clipping and best validation checkpoint. T4 is the intended test target; the new integrated configuration has not yet been benchmarked on a T4. Reduce batch or width if memory is constrained.

### Infer from an existing processed case

```bash
python -m racklab infer --checkpoint runs/official/model.pt --case data/official/cases/CASE.npz --out runs/official/inference.npz
```

Replace CASE.npz with an actual path from manifest.json. Inference needs the same preprocessing, shape and geometry features as training. In this dataset, cached test files also contain reference labels for evaluation; the network consumes only x.

### Produce the LinkedIn image

Render the original reference case (high-resolution reconstruction, not neural output):

```bash
python -m racklab render --filename datasets/test/internal_899.vtu --out artifacts/reference --shape 320x48x40 --x-start 12 --x-length 10 --arrow-opacity 0.60
```

Render the trained model's held-out prediction separately:

```bash
python -m racklab render-prediction --input runs/official/test_000.npz --kind prediction --out artifacts/prediction
python -m racklab render-prediction --input runs/official/test_000.npz --kind reference --out artifacts/reference_coarse
```

A local VTU can be read with `--local /path/to/case.vtu` (also supports extensionless cache blobs). Use `--export-only` if headless OpenGL is unavailable; open the exported VTI in ParaView. The render uses temperature cuts, a high-temperature isosurface, a transparent domain outline and sparse arrows sampled along numerical trajectories. Arrow color uses the local temperature; constant length, 60% opacity, orientation from U. It does not invent rack CAD. Adjust `--x-start`, `--x-length`, `--max-arrows`, `--arrow-spacing`, `--arrow-length`, `--image-size 2560 1440`. On Colab, VTK 9.5+ with libegl1 supports headless EGL; if rendering is not supported, avoid restarting training, export VTI and render externally. See [PyVista installation](https://docs.pyvista.org/getting-started/installation).

**Important:** Official dataset fields are supplied normalized. The renderer labels T in stored units and U trajectories in stored field coordinates by default. For physical U, supply verified affine transform `--u-scale sx sy sz --u-offset bx by bz --verified-u`; do not guess the original scaling. The reference and prediction screenshots must be identified correctly. A high-resolution reference visualization is not a high-resolution AI prediction.

## Outputs

| Path | Description |
|---|---|
| data/official/manifest.json | Source revision, explicit splits, geometry fingerprints, coverage and preprocessing settings |
| data/official/cases/*.npz | Compact tensors, masks, original bounds and case metadata |
| runs/official/model.pt | Best validation checkpoint, scaling derived from training only |
| runs/official/history.json | Standardized validation MSE by epoch |
| runs/official/metrics.json | Held-out MAE/RMSE per field, train-mean baseline, timing, VRAM, geometry audit |
| runs/official/test_*.npz | Reference/prediction with mask and geometry |
| artifacts/*/*.vti | VTK ImageData (cell fields) for ParaView |
| artifacts/*/detail_cfd.vtu, streamlines.vtp | Cropped fluid and rendered trajectories |
| artifacts/*/racklab_thermal_arrows_4k.png | 4K screenshot by default |

To view the modular workflow in Colab, upload this ZIP and open notebooks/02_official_pipeline_colab.ipynb. The original lab is notebooks/01_reduced_physics_lab.ipynb.

## Why geometry-aware masking matters

The first experiment in Colab had an interesting failure mode: the source files have a common 40 × 4 × 3.2 coordinate bounding box and dense point samples. Naive voxelization gave 100% occupancy across all cases and discarded `vtkValidPointMask` and `wallDistance`. Consequently, the initial inputs could be identical even though the targets differ. A decreasing loss alone is not evidence of learned geometric generalization.

This revision reads the actual point fields with an explicit VTK XML reader, respects the stored geometric validity mask, averages only valid samples, and includes wallDistance alongside approximate signed-distance and coordinate features. Label validity is tracked separately from geometry to avoid target leakage. The code refuses training when all geometric inputs are identical unless a diagnostic override is requested. It reports exact geometry overlaps across splits; it does not claim that random case splits are geometry-disjoint. The native grid of NVIDIA may be much more detailed than this coarse reconstruction. Bin averaging is not a conservative mesh-to-mesh interpolation and is subject to resolution error.

## Preliminary Colab experiment (historical, not this release's benchmark)

The early version processed twelve published samples, each reporting 7,372,800 points. Validation loss fell from 0.77852 to 0.32125 over 25 epochs (58.7% relative reduction). Test MAE in stored dataset units: T 0.300906, p 0.355885, Ux 0.240542, Uy 0.304216, Uz 0.313757. The user generated a 4K temperature render, cutaway and streamline/arrow visualization. These numbers are retained for traceability but are **not a validated performance claim** for the corrected geometry-aware pipeline. See docs/PRIOR_RUN.md and docs/VALIDATION.md.

## Test and validation status

- Local CPU: voxelization, geometry/label separation, source mask, cache, split, statistics, arrow sampling, native extensionless VTK read and VTI round-trip.
- Automated Torch CPU test supplied; not run locally because Torch is absent.
- Colab: predecessor's 12-case training and image rendering succeeded, according to the provided run logs. New modular integration and T4 benchmark must be rerun.
- GitHub CPU CI configuration provided; not executed or published by this handoff.
- No actual official VTU payloads, checkpoints, GPU measurements or final arrow image bundled. Generate those in your Colab or local runtime.

## Sources and attribution

- [NVIDIA PhysicsNeMo official data-center example](https://docs.nvidia.com/physicsnemo/26.05/physicsnemo/examples/cfd/datacenter/README.html)
- [NVIDIA/physicsnemo source repository](https://github.com/NVIDIA/physicsnemo/tree/main/examples/cfd/datacenter)
- [NVIDIA/Wistron PhysicsNeMo Datacenter CFD dataset](https://huggingface.co/datasets/nvidia/PhysicsNeMo-Datacenter-CFD) (dataset card lists Apache-2.0)
- [NVIDIA NGC dataset and reference OpenFOAM configuration](https://catalog.ngc.nvidia.com/orgs/nvidia/physicsnemo/resources/physicsnemo_datacenter_cfd_dataset)
- [PyVista streamline integration](https://docs.pyvista.org/api/core/_autosummary/pyvista.datasetfilters.streamlines_from_source)

NVIDIA and Wistron are the dataset/example contributors; RackLab is an independent research prototype. Do not imply an endorsement, NVIDIA affiliation, or exact reproduction. The reference OpenFOAM setup masks some proprietary aspects. The project code's public license is intentionally undecided; the owner should choose a license before publishing. The original dataset is not redistributed here.
