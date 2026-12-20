# RackLab project instructions for coding agents

- Read README.md, CODEX_HANDOFF.md and docs/VALIDATION.md first.
- Keep the official supervised pipeline, reduced physics notebook and analytic fixture strictly separate. Never present the fixture as CFD or apply the simplified resistive PDE to official normalized targets.
- Respect vtkValidPointMask and wallDistance; no target-derived geometry, no randomized voxel-based train/test split, no fitting normalization on test data.
- Always retain the original held-out test split, baseline, geometry audit and field units. Compare new results to the train-only mean-field baseline.
- Do not label normalized temperature as °C or normalized U as m/s without verified statistics. Do not call reference renders AI predictions.
- Use explicit VTU reader for Hugging Face blobs; maintain offline fixture tests.
- Test CPU with python -m unittest discover -s tests -v and run Colab T4 full pipeline when GPU is available.
- Do not check in official VTUs, cached tensors, checkpoints, credentials, private paths or unapproved images. Do not use the NVIDIA logo or imply affiliation.
- Do not push to a remote repository without owner's confirmation of destination and authorization. Check staged files and license choice first.
