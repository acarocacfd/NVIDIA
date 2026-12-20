# Handoff to Codex

Open the extracted folder in Codex. Suggested first prompt:

> Inspect this RackLab repository as an AI/CFD engineering project. Read AGENTS.md, README.md and docs/VALIDATION.md. Create a clean Python environment, install dependencies without replacing the intended CUDA build, execute the complete offline test and demo-train/inference pipeline, then validate the official pipeline on a small real VTU subset. Fix concrete failures and add regression tests. Check geometry fingerprint variation, source mask coverage, wallDistance, validation selection and held-out performance against train-mean baseline. Confirm reference vs predicted VTI/render and arrow shading. Report command logs and limitations, not invented metrics. Prepare a clean Git commit (no large files or secrets). Ask me which GitHub repo, visibility and license to use before pushing.

## Suggested release gates

1. `python -m unittest discover -s tests -v` with Torch and VTK installed (no skips).
2. Run CPU demo train, checkpoint inference and export. Verify outputs numerically.
3. Download three real cases for a minimal 1/1/1 check; this checks I/O, not generalization. Inspect metadata and the source mask. Increase to 8/2/2 and compare to baseline.
4. Run on T4, record peak VRAM, wall time, and metrics in a new report.
5. Render both real reference and coarse surrogate predictions; inspect colorbar, camera, arrow count, masks and labels. Verify official normalization before claiming SI or physical streamlines.
6. Run GitHub Actions. Check git diff and staged file sizes. Do not publish data, tokens or unverified benchmarks.
7. Confirm license and remote before push. If user supplies the final 4K arrow render, add a downscaled preview under docs/assets (not the entire dataset), linking attribution.

Do not use the historical 0.32125 validation MSE as the corrected release benchmark. It belongs to the earlier pipeline whose inputs could be identical.
