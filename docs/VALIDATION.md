# Validation report

## Local environment and checks

### Fresh verification — 20 December 2026

Environment: Windows, Python 3.12, NumPy 2.5.5, SciPy 1.18.1, editable package install.

Command:

```text
python -m unittest discover -s tests -v
```

Result: **9 tests passed, 1 skipped**. The Torch test passed, including a CPU forward pass, one-epoch training, checkpoint creation and inference. The only skipped test is the native VTK round-trip because VTK was not installed in this environment.

The analytic smoke fixture was also generated successfully:

```text
python -m racklab demo --out data/demo
```

This created `data/demo/manifest.json` with eight deterministic cases. The fixture is software validation only, not CFD evidence.

- Python 3.12, NumPy and SciPy, native VTK 9.3.1.
- Unit tests: 8 passed, 1 skipped because Torch is not installed.
- Verified: real VTK vertex-grid fixture written to .vtu, renamed to an extensionless blob, explicitly read back, voxelized and exported to .vti, then reopened and numerically compared.
- Geometry features remain unchanged after removing target labels; invalid original samples are excluded; wallDistance affects geometry fingerprints; splits are reproducible and disjoint by case ID; train-only statistics; field metrics and arrow selection; cache round trip.
- CLI help, analytic demo manifest generation and compile checks passed. End-to-end CLI render --local fixture --export-only produced a VTI with 768 cells and six arrays, including 3-component U; native VTK reopened and verified it.
- Source of the reduced notebook: previously created numerical lab with 80 CPU reference configurations tested (mass/energy relative imbalances below 1e-6). Its optional legacy official-data path has been removed in favor of the modular official workflow.
- Not tested here: real official download/ingestion in new package, Torch forward/backward/inference, GPU training, PNG rendering, GitHub Actions. This environment lacks Torch, PyVista and Hugging Face Hub. No new CUDA metrics are claimed.

## Acceptance protocol

Run the gates in CODEX_HANDOFF.md. In Colab, the user already validated predecessor code against official VTU files and observed successful training and rendering, but those runs do not validate this new package or the corrected geometry pipeline.

For actual research conclusions, use larger and geometry-grouped splits where possible; inspect geometry/field resolution sensitivity, normalization, baseline comparisons, physically calibrated flow/energy consistency, and test new operating conditions only if encoded in inputs. The reference data uses fixed conditions. No physics-driven PDE residual is included in the official module until scaling and BCs are verified; physics-informed losses in the reduced notebook correspond only to its simplified solver.
