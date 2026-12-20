# Public release checklist

## Completed

- [x] Repository structure reviewed.
- [x] Official, reduced-lab and analytic-fixture tracks documented separately.
- [x] Three project visuals added under `docs/assets/` with descriptive filenames.
- [x] CPU test suite executed: 9 passed, 1 skipped because VTK is absent.
- [x] Torch forward/training/inference smoke test passed.
- [x] Analytic demo manifest generated.
- [x] `.gitignore` excludes datasets, checkpoints, generated renders, archives and secrets.
- [x] README includes reproducible commands, limitations, provenance and verification record.

## Before first push

- [ ] Choose repository owner/name and public or private visibility.
- [ ] Choose a license. The current code intentionally does not assume one.
- [ ] Install VTK and run the native VTU/VTI test if VTK rendering is part of the release claim.
- [ ] If claiming official-data benchmark numbers, rerun the corrected 8/2/2 pipeline and record metrics against the train-only baseline.
- [ ] Review staged files and confirm no official data, checkpoints, credentials or private paths are present.
- [ ] Add the GitHub remote only after confirming its exact destination.
