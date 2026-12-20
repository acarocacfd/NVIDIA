"""Training/evaluation. No unverified Navier-Stokes loss on normalized official data."""
from pathlib import Path
import json
import time
import numpy as np
from .data import load_case, FIELDS, FEATURES, SCHEMA_VERSION

def load_split(manifest):
    manifest=Path(manifest); meta=json.loads(manifest.read_text())
    if meta["schema"] != SCHEMA_VERSION: raise ValueError("Stale manifest schema")
    records=meta["cases"]
    ids=[r["case_id"] for r in records]
    if len(set(ids))!=len(ids): raise ValueError("Case overlap across splits")
    cases={s:[] for s in ("train","val","test")}
    for r in records:
        item=load_case(manifest.parent/r["file"])
        if item.meta["fingerprint"]!=r["fingerprint"] or item.meta["case_id"]!=r["case_id"]:
            raise ValueError("Manifest/cache mismatch")
        cases[r["split"]].append(item)
    if not all(cases.values()): raise ValueError("Empty split")
    return meta,cases

def audit_geometry(cases):
    fingerprints={s:set(c.meta["fingerprint"] for c in cs) for s,cs in cases.items()}
    return {"unique_geometry":{s:len(v) for s,v in fingerprints.items()},
            "train_test_duplicate_geometry":len(fingerprints["train"] & fingerprints["test"]),
            "train_val_duplicate_geometry":len(fingerprints["train"] & fingerprints["val"]),
            "all_input_identical":len(set.union(*fingerprints.values()))==1}

def train_statistics(cases):
    # Pooled train voxels only, independent of test/validation.
    count=0; sums=np.zeros(5); squares=np.zeros(5)
    for c in cases:
        v=c.y[:,c.mask].astype(np.float64)
        count+=v.shape[1]; sums+=v.sum(axis=1); squares+=(v*v).sum(axis=1)
    mu=sums/count
    sigma=np.sqrt(np.maximum(squares/count-mu**2,1e-12))
    return mu.astype(np.float32),sigma.astype(np.float32)

def mean_field(cases,mu):
    sums=np.zeros_like(cases[0].y,dtype=np.float64)
    cnt=np.zeros(cases[0].mask.shape,dtype=np.int64)
    for c in cases:
        sums+=c.y*c.mask[None]; cnt+=c.mask
    return np.divide(sums,cnt[None],where=cnt[None]>0,
                     out=np.broadcast_to(mu[:,None,None,None],sums.shape).copy().astype(np.float64)).astype(np.float32)

def metrics(pred,c):
    d=(pred-c.y)[:,c.mask].astype(np.float64)
    return {f:{"mae":float(np.abs(v).mean()),"rmse":float(np.sqrt((v*v).mean()))}
            for f,v in zip(FIELDS,d)}

def train(manifest,out,epochs=30,batch=2,width=16,seed=42,device_arg="auto",allow_identical=False):
    import torch
    from torch.utils.data import TensorDataset,DataLoader
    from .model import UNet3D,masked_loss
    if min(epochs,batch)<1:raise ValueError("epochs and batch must be positive")
    meta,cs=load_split(manifest)
    audit=audit_geometry(cs)
    print("Geometry audit:",json.dumps(audit),flush=True)
    if audit["all_input_identical"] and not allow_identical:
        raise ValueError("Identical geometry inputs: network cannot distinguish scenarios. "
                         "Use a varying dataset or explicit operating conditions; "
                         "only override for diagnostic run.")
    if audit["unique_geometry"]["train"]<2:
        print("WARNING: fewer than 2 training geometries; generalization is not established.")
    if audit["train_test_duplicate_geometry"]:
        print("WARNING: duplicate exact geometry features across train/test. This is not proof of unseen geometry.")
    mu,sigma=train_statistics(cs["train"])
    mean=mean_field(cs["train"],mu)
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_arg=="auto" else device_arg)
    amp=device.type=="cuda"
    if amp and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(seed); np.random.seed(seed)
    if amp:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(min(4,torch.get_num_threads()))
    net=UNet3D(width).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=8e-4,weight_decay=1e-4)
    try: scaler=torch.amp.GradScaler("cuda",enabled=amp)
    except (AttributeError,TypeError): scaler=torch.cuda.amp.GradScaler(enabled=amp)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-4)
    def loader(split,shuffle=False):
        samples=cs[split]
        x=np.stack([c.x for c in samples])
        mask=np.stack([c.mask for c in samples])
        yt=(np.stack([c.y for c in samples])-mu[None,:,None,None,None])/sigma[None,:,None,None,None]
        y=np.where(mask[:,None],yt,0).astype(np.float32)
        return DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(mask)),
                          batch_size=batch,shuffle=shuffle,pin_memory=amp,num_workers=0,
                          generator=torch.Generator().manual_seed(seed))
    tr=loader("train",True); va=loader("val")
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    history=[]; best=float("inf"); best_state=None; tic=time.perf_counter()
    for ep in range(1,epochs+1):
        net.train()
        for a,b,m in tr:
            a,b,m=(v.to(device,non_blocking=amp) for v in (a,b,m))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                pr=net(a)
            loss=masked_loss(pr,b,m)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            scaler.step(opt);scaler.update()
        scheduler.step()
        net.eval(); numerator=0.; denominator=0
        with torch.no_grad():
            for a,b,m in va:
                a,b,m=(v.to(device) for v in (a,b,m))
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):pr=net(a)
                weight=int(m.sum())*5
                numerator+=float(masked_loss(pr,b,m))*weight; denominator+=weight
        val=numerator/denominator
        if val<best:
            best=val
            best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        history.append(dict(epoch=ep,val_mse_standardized=val))
        if ep==1 or ep%5==0 or ep==epochs: print(f"Epoch {ep}/{epochs} val={val:.6f}",flush=True)
    if best_state is None: raise RuntimeError("No checkpoint selected")
    net.load_state_dict(best_state); net.eval()
    torch.save(dict(state_dict=best_state,width=width,shape=list(meta["shape"]),mean=mu.tolist(),std=sigma.tolist(),
                    features=list(FEATURES),fields=list(FIELDS),schema=SCHEMA_VERSION),out/"model.pt")
    (out/"history.json").write_text(json.dumps(history,indent=2))
    report=[]
    for idx,c in enumerate(cs["test"]):
        a=torch.from_numpy(c.x[None]).to(device)
        with torch.no_grad():
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp): yp=net(a)
        pred=yp.float().cpu().numpy()[0]*sigma[:,None,None,None]+mu[:,None,None,None]
        pred=np.where(c.mask[None],pred,0).astype(np.float32)
        np.savez_compressed(out/f"test_{idx:03}.npz",prediction=pred,reference=c.y,x=c.x,mask=c.mask,
                            geometry_mask=c.x[0]>.5,bounds=c.bounds,case_id=c.meta["case_id"])
        report.append(dict(case_id=c.meta["case_id"],surrogate=metrics(pred,c),train_mean=metrics(mean,c)))
    summary={kind:{f:{metric:float(np.mean([r[kind][f][metric] for r in report]))
                     for metric in ("mae","rmse")} for f in FIELDS} for kind in ("surrogate","train_mean")}
    a=torch.from_numpy(cs["test"][0].x[None]).to(device)
    with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
        for _ in range(5):net(a)
        if amp: torch.cuda.synchronize()
        ts=[]
        for _ in range(20):
            t=time.perf_counter(); net(a)
            if amp: torch.cuda.synchronize()
            ts.append(1000*(time.perf_counter()-t))
    result=dict(source=meta["source"],revision=meta.get("revision"),units="stored dataset units",
                audit=audit,device=str(device),amp=amp,epochs=epochs,model_width=width,batch=batch,
                ntrain=len(cs["train"]),nval=len(cs["val"]),ntest=len(cs["test"]),
                best_val_mse_standardized=best,training_and_evaluation_seconds=time.perf_counter()-tic,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if amp else None,
                latency_ms={"p50":float(np.median(ts)),"p95":float(np.quantile(ts,.95)),
                            "scope":"forward only, input already on device"},
                macro_case_average=summary,test_cases=report)
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(summary,indent=2)); return result
