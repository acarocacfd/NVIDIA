"""Inference from a cached geometry tensor; never fit scaling at inference."""
from pathlib import Path
import numpy as np
from .data import load_case, FEATURES, FIELDS, SCHEMA_VERSION

def infer(checkpoint,case,out,device_arg="auto"):
    import torch
    from .model import UNet3D
    c=load_case(case)
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_arg=="auto" else device_arg)
    checkpoint=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if checkpoint["schema"]!=SCHEMA_VERSION or checkpoint["features"]!=list(FEATURES) or checkpoint["fields"]!=list(FIELDS):
        raise ValueError("Incompatible checkpoint schema")
    if tuple(checkpoint["shape"])!=c.mask.shape:
        raise ValueError("Use checkpoint grid shape for input preprocessing")
    model=UNet3D(checkpoint["width"]).to(device)
    model.load_state_dict(checkpoint["state_dict"]);model.eval()
    with torch.no_grad():
        y=model(torch.from_numpy(c.x[None]).to(device)).cpu().numpy()[0]
    y=y*np.array(checkpoint["std"],np.float32)[:,None,None,None]+np.array(checkpoint["mean"],np.float32)[:,None,None,None]
    geometry=c.x[0]>.5; y=np.where(geometry[None],y,0).astype(np.float32)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,prediction=y,reference=c.y,x=c.x,mask=c.mask,geometry_mask=geometry,
                        bounds=c.bounds,case_id=c.meta["case_id"])
    return out
