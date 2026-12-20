# Historical Colab experiment — data supplied by Alejandro

This records the run that motivated the corrected modular package, not a fresh benchmark. Twelve official VTUs were processed; every file printed points=7,372,800, cells=7,372,800, bounding box x 0–40, y -3.95–0.05, z 0–3.2 in source coordinates; point arrays T, U, p, wallDistance, vtkValidPointMask. The earlier voxelizer reported all 12,288 coarse voxels occupied; it had not used the original validity mask/wallDistance as geometry inputs. No SI conversion was verified.

## Case split

- Train: internal_157, internal_65, internal_159, internal_569, internal_420, internal_417, internal_600, internal_163.
- Validation: internal_237, internal_71 (official train directory).
- Test: internal_899, internal_89 (official test directory).

| Epoch | Standardized validation MSE |
|---:|---:|
|1|0.77852|
|5|0.55167|
|10|0.46443|
|15|0.39209|
|20|0.36616|
|25|0.32125|

Relative decrease: about 58.7%. This is not a measured accuracy gain or verified generalization.

| Field | MAE, stored units |
|---|---:|
|T|0.300906|
|p|0.355885|
|Ux|0.240542|
|Uy|0.304216|
|Uz|0.313757|

The user reported a successful 4K reference render; streamlines returned 5903 points. The final arrow render was described as visually satisfactory by the user, but was not supplied with this handoff. No GPU runtime or peak VRAM was supplied. Prior test outputs do not establish a successful official PINN, a calibrated twin or speedup relative to OpenFOAM.
