"""Read native CFD point samples and rasterize without crossing invalid regions.

The NVIDIA VTU cases observed in Colab contain 7,372,800 points and vertex cells
with T, U, p, wallDistance and vtkValidPointMask in point_data. Never run
volume-cell interpolation on these point-cloud VTUs. Each field is averaged
over the *valid* source samples in a Cartesian bin, not volume-conservative.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.ndimage import distance_transform_edt

REPO = "nvidia/PhysicsNeMo-Datacenter-CFD"
SCHEMA_VERSION = 3
FIELDS = ("T", "p", "Ux", "Uy", "Uz")
FEATURES = ("mask", "valid_fraction", "wallDistance", "approx_sdf",
            "x", "y", "z", "log_Lx", "log_Ly", "log_Lz")


@dataclass
class PointCase:
    xyz: np.ndarray
    wall: np.ndarray
    valid: np.ndarray
    fields: np.ndarray
    bounds: np.ndarray


@dataclass
class VoxelCase:
    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    bounds: np.ndarray
    meta: dict


def parse_shape(text: str) -> tuple[int, int, int]:
    shape = tuple(int(i) for i in text.lower().replace("x", ",").split(","))
    if len(shape) != 3 or min(shape) < 4 or any(v % 4 for v in shape):
        raise ValueError("Shape must be three positive multiples of 4, e.g. 128x24x16")
    return shape


def read_vtu(path: str | Path) -> PointCase:
    """Explicit VTK XML reader works on extensionless Hugging Face cache blobs."""
    try:
        from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
        from vtkmodules.util.numpy_support import vtk_to_numpy
    except ImportError as exc:
        raise RuntimeError("Install the official extra: pip install -e '.[official]'") from exc
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    mesh = reader.GetOutput()
    if mesh.GetNumberOfPoints() <= 0:
        raise ValueError(f"Empty or unreadable VTU: {path}")
    pd = mesh.GetPointData()
    available = [pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays())]
    def get(name, components=1):
        arr = pd.GetArray(name)
        if arr is None:
            raise ValueError(f"Required point field {name!r} missing. Found {available}. "
                             "Do not silently invent geometry or reinterpret cell fields.")
        values = vtk_to_numpy(arr).reshape(mesh.GetNumberOfPoints(), -1)
        if values.shape[1] != components:
            raise ValueError(f"{name}: expected {components} components, got {values.shape}")
        return values
    xyz = vtk_to_numpy(mesh.GetPoints().GetData())
    wall = get("wallDistance")[:, 0]
    raw_mask = get("vtkValidPointMask")[:, 0]
    valid = np.isfinite(raw_mask) & (raw_mask > 0)
    fields = np.concatenate([get("T"), get("p"), get("U", 3)], axis=1).astype(np.float32, copy=False)
    bounds = np.asarray(mesh.GetBounds(), dtype=np.float64).reshape(3, 2)
    # Copy VTK-backed views before the reader and mesh leave scope.
    return PointCase(xyz.copy(), wall.copy(), valid, fields, bounds)


def voxelize(case: PointCase, shape=(128, 24, 16), threshold=0.5,
             chunk=200_000, case_id="unknown") -> VoxelCase:
    """Rasterize geometric features independently of target field values.

    x[0] physical-domain approximation; mask separately excludes missing labels.
    Geometry is never derived from T/p/U. Cells with insufficient valid source
    coverage stay masked. Majority-vote geometry is an approximation.
    """
    shape = tuple(int(v) for v in shape)
    if len(shape) != 3 or min(shape) < 1 or not (0 < threshold <= 1) or chunk < 1:
        raise ValueError("Invalid voxelization settings")
    xyz, wall, valid, fields = case.xyz, case.wall, case.valid, case.fields
    n = len(xyz)
    if xyz.shape != (n, 3) or wall.shape != (n,) or valid.shape != (n,) or fields.shape != (n, 5):
        raise ValueError("Inconsistent source array shapes")
    bounds = np.asarray(case.bounds, dtype=np.float64)
    lengths = bounds[:, 1] - bounds[:, 0]
    if not np.isfinite(bounds).all() or np.any(lengths <= 0):
        raise ValueError("Invalid source bounds")
    spacing = lengths / np.array(shape)
    nvox = int(np.prod(shape))
    total = np.zeros(nvox, np.int64)
    geom_count = np.zeros(nvox, np.int64)
    label_count = np.zeros(nvox, np.int64)
    wall_sum = np.zeros(nvox, np.float64)
    field_sum = np.zeros((5, nvox), np.float64)
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        q = xyz[sl]
        finite = np.isfinite(q).all(axis=1)
        q = q[finite]
        ijk = np.floor((q - bounds[:,0]) / spacing).astype(np.int64)
        # VTK extrema fall on the upper edge of the last cell.
        ijk = np.clip(ijk, 0, np.array(shape) - 1)
        ix = np.ravel_multi_index(ijk.T, shape)
        total += np.bincount(ix, minlength=nvox)
        w = wall[sl][finite]
        good = valid[sl][finite] & np.isfinite(w)
        geom_count += np.bincount(ix[good], minlength=nvox)
        wall_sum += np.bincount(ix[good], weights=w[good], minlength=nvox)
        f = fields[sl][finite]
        labels = good & np.isfinite(f).all(axis=1)
        label_count += np.bincount(ix[labels], minlength=nvox)
        for channel in range(5):
            field_sum[channel] += np.bincount(ix[labels], weights=f[labels, channel], minlength=nvox)
    fraction = geom_count / np.maximum(total, 1)
    geom = ((fraction >= threshold) & (geom_count > 0)).reshape(shape)
    mask = geom & (label_count.reshape(shape) > 0)
    if not mask.any():
        raise ValueError(f"{case_id}: no labelled valid voxels; inspect actual source mask/fields")
    avgwall = np.divide(wall_sum, geom_count, out=np.zeros_like(wall_sum),
                        where=geom_count > 0).reshape(shape)
    y = np.divide(field_sum, label_count[None], out=np.zeros_like(field_sum),
                  where=label_count[None] > 0).reshape(5, *shape)
    y = np.where(mask[None], y, 0).astype(np.float32)
    # SDF is a voxel mask approximation, positive on represented fluid; it is
    # complementary to the dataset's wallDistance, not the proprietary CAD SDF.
    inside = distance_transform_edt(np.pad(geom, 1), sampling=spacing)[1:-1,1:-1,1:-1]
    outside = distance_transform_edt(~geom, sampling=spacing)
    sdf = (inside - outside) / lengths.max()
    grids = np.meshgrid(*[2*(np.arange(v)+.5)/v-1 for v in shape], indexing="ij")
    dims = np.broadcast_to(np.log(lengths)[:,None,None,None], (3,*shape))
    x = np.concatenate([geom[None], fraction.reshape(shape)[None],
                        np.where(geom, avgwall, 0)[None], sdf[None],
                        np.stack(grids), dims], axis=0).astype(np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite output")
    fingerprint = hashlib.sha256(x.tobytes()).hexdigest()
    meta = dict(schema=SCHEMA_VERSION, case_id=str(case_id), source_points=n,
                source_valid_fraction=float(np.mean(valid)), geometry_voxel_fraction=float(geom.mean()),
                label_voxel_fraction=float(mask.mean()), shape=list(shape), threshold=float(threshold),
                fingerprint=fingerprint, field_units="stored dataset units")
    return VoxelCase(x, y, mask, bounds, meta)


def save_case(path: Path, item: VoxelCase):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, x=item.x, y=item.y, mask=item.mask,
                        bounds=item.bounds, meta=json.dumps(item.meta))
    temp.replace(path)


def load_case(path: Path) -> VoxelCase:
    with np.load(path, allow_pickle=False) as npz:
        item = VoxelCase(npz["x"], npz["y"], npz["mask"], npz["bounds"],
                         json.loads(str(npz["meta"].item())))
    if item.meta.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Stale cache schema {path}; reprepare dataset")
    shape = tuple(item.meta["shape"])
    if item.x.shape != (len(FEATURES),*shape) or item.y.shape != (5,*shape) or item.mask.shape != shape:
        raise ValueError(f"Bad cached shape: {path}")
    if not np.isfinite(item.x).all() or not np.isfinite(item.y).all() or not item.mask.any():
        raise ValueError(f"Invalid cached arrays: {path}")
    if np.any(item.mask & ~(item.x[0] > 0.5)):
        raise ValueError("Label mask must be a subset of the geometry mask")
    return item


def select_cases(train_names, test_names, ntrain, nval, ntest, seed=42):
    if min(ntrain,nval,ntest) < 1:
        raise ValueError("Each split must contain at least one case")
    train = sorted(set(map(str, train_names)))
    test = sorted(set(map(str, test_names)))
    if set(train) & set(test):
        raise ValueError("Official train/test overlap")
    if ntrain+nval>len(train) or ntest>len(test):
        raise ValueError("Requested split exceeds available case count")
    rng=np.random.default_rng(seed)
    chosen = rng.choice(train, ntrain+nval, replace=False).tolist()
    return {"train":chosen[:ntrain],"val":chosen[ntrain:],"test":rng.choice(test,ntest,replace=False).tolist()}


def write_manifest(root, records, shape, threshold, source, revision=None):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    out=dict(schema=SCHEMA_VERSION,source=source,revision=revision,shape=list(shape),
             threshold=float(threshold),features=list(FEATURES),fields=list(FIELDS),cases=records)
    p=root/"manifest.json"; tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,indent=2),encoding="utf-8"); tmp.replace(p)
    return p


def prepare_official(root, shape, ntrain, nval, ntest, seed=42, threshold=.5, revision="main"):
    from huggingface_hub import HfApi, hf_hub_download
    api=HfApi()
    pinned=api.dataset_info(REPO, revision=revision).sha
    files=api.list_repo_files(REPO,repo_type="dataset",revision=pinned)
    splits=select_cases([p for p in files if p.startswith("datasets/train/") and p.endswith(".vtu")],
                        [p for p in files if p.startswith("datasets/test/") and p.endswith(".vtu")],
                        ntrain,nval,ntest,seed)
    root=Path(root); records=[]
    for split,names in splits.items():
        for name in names:
            tag=hashlib.sha256(f"{pinned}:{name}:{shape}:{threshold}:{SCHEMA_VERSION}".encode()).hexdigest()[:12]
            cache=root/"cases"/f"{Path(name).stem}_{tag}.npz"
            if cache.exists():
                item=load_case(cache)
            else:
                local=hf_hub_download(REPO,repo_type="dataset",revision=pinned,filename=str(name))
                item=voxelize(read_vtu(local),shape,threshold,case_id=name)
                save_case(cache,item)
            print(f"{split:5} {name} valid={item.meta['label_voxel_fraction']:.2%} "
                  f"source={item.meta['source_valid_fraction']:.2%}",flush=True)
            records.append(dict(split=split,file=cache.relative_to(root).as_posix(),**item.meta))
    return write_manifest(root,records,shape,threshold,REPO,pinned)


def demo_point_case(seed=0, shape=(24, 12, 8)):
    """Synthetic analytic fixture, NOT CFD; geometry varies for smoke tests."""
    rng=np.random.default_rng(seed)
    bounds=np.array([[0.,6.],[-2.,2.],[0.,3.]])
    xx=np.meshgrid(*[(np.arange(n)+.5)*(b-a)/n+a for n,(a,b) in zip(shape,bounds)],indexing="ij")
    xyz=np.stack(xx,axis=-1).reshape(-1,3)
    x,y,z=xyz.T
    radius=.35+.06*(seed%5)
    mask=~(((x-2.5-.1*(seed%3))**2+(y+.4)**2)<radius**2)
    wall=np.minimum.reduce([x,6-x,y+2,2-y,z,3-z]).astype(np.float32)
    wall[~mask]=0
    t=.4+.5*np.exp(-(y-.15*(seed%3))**2)*(z/3)+.03*np.sin(x)
    p=1-x/6
    u=np.stack([.8+.1*np.cos(y),.12*np.sin(x),.08*np.cos(z)],axis=1)
    return PointCase(xyz,wall,mask,np.column_stack([t,p,u]).astype(np.float32),bounds)


def prepare_demo(root,shape=(16,8,8), ntrain=4,nval=2,ntest=2):
    root=Path(root); records=[]
    for i,split in enumerate(["train"]*ntrain+["val"]*nval+["test"]*ntest):
        item=voxelize(demo_point_case(i),shape,case_id=f"demo_{i}")
        p=root/"cases"/f"demo_{i}.npz"; save_case(p,item)
        records.append(dict(split=split,file=p.relative_to(root).as_posix(),**item.meta))
    return write_manifest(root,records,shape,.5,"synthetic analytic smoke fixture (not CFD)")
