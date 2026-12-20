"""Export ParaView VTI and render masked fields with temperature-colored arrows.

Rendering does not train anything. U trajectories are in stored dataset space
unless verified component-wise affine denormalization is provided.
"""
from pathlib import Path
import numpy as np
from .data import VoxelCase, voxelize, read_vtu, REPO

def vtk_vector(y):
    return np.column_stack([v.ravel(order="F") for v in y]).astype(np.float32)

def write_vti(path, case: VoxelCase, velocity_scale=(1,1,1), velocity_offset=(0,0,0)):
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkIOXML import vtkXMLImageDataWriter
    from vtkmodules.util.numpy_support import numpy_to_vtk
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    shape=case.mask.shape
    bounds=case.bounds
    image=vtkImageData()
    image.SetDimensions(*(int(v+1) for v in shape))
    image.SetOrigin(*(float(v) for v in bounds[:,0]))
    image.SetSpacing(*((bounds[:,1]-bounds[:,0])/shape))
    def add(name,values):
        a=numpy_to_vtk(np.ascontiguousarray(values),deep=True)
        a.SetName(name); image.GetCellData().AddArray(a)
    add("T",case.y[0].ravel(order="F"))
    add("p",case.y[1].ravel(order="F"))
    u=case.y[2:]*np.asarray(velocity_scale)[:,None,None,None]+np.asarray(velocity_offset)[:,None,None,None]
    u=np.where(case.mask[None],u,0)
    add("U",vtk_vector(u))
    add("geometry_mask",case.x[0].ravel(order="F").astype(np.float32))
    add("fluid_mask",case.mask.ravel(order="F").astype(np.float32))
    add("wallDistance",case.x[2].ravel(order="F").astype(np.float32))
    writer=vtkXMLImageDataWriter();writer.SetInputData(image);writer.SetFileName(str(path))
    if writer.Write()!=1: raise RuntimeError("VTK failed to write " + str(path))
    return path

def arrow_indices(lines,points,spacing=.40,max_arrows=300,seed=42):
    """One arrow every spacing along each polyline, then spatial de-duplication."""
    ids=[]; c=0
    while c<len(lines):
        n=int(lines[c]); idx=lines[c+1:c+1+n]; c+=n+1
        if n<2:continue
        dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points[idx],axis=0),axis=1))]
        steps=np.arange(spacing/2,dist[-1],spacing)
        ids.extend(idx[np.clip(np.searchsorted(dist,steps),0,n-1)])
    ids=np.unique(ids).astype(int)
    if not len(ids):return ids
    _,keep=np.unique(np.floor(points[ids]/(spacing*.625)).astype(np.int64),axis=0,return_index=True)
    ids=ids[keep]
    if len(ids)>max_arrows:ids=np.random.default_rng(seed).choice(ids,max_arrows,replace=False)
    return ids

def render_vti(vti,out,x_start=12.,x_length=10.,n_streamlines=180,
               arrow_spacing=.40,arrow_length=.20,arrow_opacity=.60,max_arrows=300,
               size=(3840,2160),source_label="OpenFOAM reference",physical_u=False):
    import pyvista as pv
    pv.OFF_SCREEN=True
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    grid=pv.read(str(vti),force_ext=".vti")
    nx,ny,nz=np.array(grid.dimensions)-1
    if x_length<=0 or arrow_spacing<=0 or arrow_length<=0 or n_streamlines<1 or max_arrows<1 or not 0<=arrow_opacity<=1:
        raise ValueError("Invalid render settings")
    i0=int(np.clip(np.floor((x_start-grid.origin[0])/grid.spacing[0]),0,nx-1))
    i1=int(np.clip(np.ceil((x_start+x_length-grid.origin[0])/grid.spacing[0]),i0+1,nx))
    region=grid.extract_subset([i0,i1,0,ny,0,nz])
    detail=region.threshold(.5,scalars="fluid_mask",preference="cell")
    if not detail.n_cells: raise ValueError("No valid CFD cells in crop")
    detail=detail.cell_data_to_point_data(pass_cell_data=True)
    center=np.asarray(detail.center); bounds=np.array(detail.bounds).reshape(3,2)
    lengths=bounds[:,1]-bounds[:,0]
    centroids=detail.cell_centers(vertex=False).points
    speed=np.linalg.norm(np.asarray(detail.cell_data["U"]),axis=1)
    candidates=np.flatnonzero(np.isfinite(speed)&(speed>max(1e-10,np.percentile(speed,35))))
    if len(candidates)==0:candidates=np.flatnonzero(np.isfinite(speed)&(speed>1e-10))
    streams=None
    if len(candidates):
        rng=np.random.default_rng(42)
        seeds=pv.PolyData(centroids[rng.choice(candidates,min(n_streamlines,len(candidates)),replace=False)])
        streams=detail.streamlines_from_source(seeds,vectors="U",integrator_type=45,
                    integration_direction="both",initial_step_length=.2,max_length=max(1.,1.5*lengths[0]),
                    max_steps=1500,terminal_speed=1e-8,compute_vorticity=False)
    t=np.asarray(detail.point_data["T"])
    clim=tuple(float(x) for x in np.percentile(t,[2,98]))
    if clim[1]<=clim[0]:clim=(clim[0]-1e-6,clim[0]+1e-6)
    planes=[detail.slice(normal="z",origin=(center[0],center[1],bounds[2,0]+.45*lengths[2])),
            detail.slice(normal="y",origin=(center[0],bounds[1,0]+.72*lengths[1],center[2]))]
    plotter=pv.Plotter(off_screen=True,window_size=size)
    plotter.set_background("#080D16")
    # EGL may not support FXAA. Avoid supersampling 4K unless explicitly requested.
    try: surface=detail.extract_surface(algorithm="dataset_surface")
    except TypeError: surface=detail.extract_surface()
    plotter.add_mesh(surface,color="#587387",opacity=.10,show_scalar_bar=False)
    plotter.add_mesh(detail.outline(),color="#667D90",line_width=1.5)
    actor=None
    for plane,opacity in zip(planes,[.78,.54]):
        if plane.n_points:
            actor=plotter.add_mesh(plane,scalars="T",cmap="inferno",clim=clim,opacity=opacity,show_scalar_bar=False)
    hot=float(np.percentile(t,90))
    if t.min()<hot<t.max():
        iso=detail.contour(isosurfaces=[hot],scalars="T")
        if iso.n_points:
            plotter.add_mesh(iso,color="#FF652E",opacity=.20,smooth_shading=True,show_scalar_bar=False)
    n_arrows=0
    if streams is not None and streams.n_lines:
        ids=arrow_indices(streams.lines,streams.points,arrow_spacing,max_arrows)
        if len(ids):
            sampled=pv.PolyData(streams.points[ids]).sample(detail)
            u=np.asarray(sampled.point_data["U"]); temp=np.asarray(sampled.point_data["T"]).reshape(-1)
            mag=np.linalg.norm(u,axis=1)
            valid=(np.asarray(sampled.point_data["vtkValidPointMask"]).reshape(-1)>0)&np.isfinite(temp)&np.isfinite(u).all(axis=1)&(mag>1e-8)
            if valid.any():
                cloud=pv.PolyData(sampled.points[valid]);cloud["direction"]=u[valid]/mag[valid,None]
                cloud["T"]=temp[valid]
                arrows=cloud.glyph(orient="direction",scale=False,factor=arrow_length,
                                   geom=pv.Arrow(tip_length=.28,tip_radius=.10,shaft_radius=.025,scale=1.0))
                plotter.add_mesh(arrows,scalars="T",cmap="inferno",clim=clim,opacity=arrow_opacity,
                                 smooth_shading=True,ambient=.65,diffuse=.35,show_scalar_bar=False)
                n_arrows=int(valid.sum())
        streams.save(out/"streamlines.vtp")
    if actor is not None:
        plotter.add_scalar_bar(title="Temperature | stored units",mapper=actor.mapper,color="white",
                               vertical=False,position_x=.30,position_y=.055,width=.40,height=.04,n_labels=5)
    plotter.add_text("RACKLAB 3D",position="upper_left",font_size=30,color="white")
    qualifier="descaled U (user supplied)" if physical_u else "stored U trajectories"
    plotter.add_text(f"{source_label} | {qualifier}",position="lower_left",font_size=16,color="#A8BCCB")
    plotter.camera_position=[tuple(center+lengths*np.array([.70,-2.10,1.90])),tuple(center),(0,0,1)]
    plotter.enable_parallel_projection();plotter.reset_camera();plotter.camera.zoom(1.12)
    png=out/"racklab_thermal_arrows_4k.png"
    plotter.show(screenshot=str(png),jupyter_backend="none")
    detail.save(out/"detail_cfd.vtu")
    print(f"Rendered {n_arrows} arrows, file {png}")
    return png

def render_official(out,shape,threshold=.5,filename=None,local=None,revision="main",export_only=False,
                    velocity_scale=(1,1,1), velocity_offset=(0,0,0),verified_u=False,**kwargs):
    if local is None:
        from huggingface_hub import hf_hub_download
        local=hf_hub_download(REPO,repo_type="dataset",revision=revision,
                              filename=filename or "datasets/test/internal_899.vtu")
    item=voxelize(read_vtu(local),shape,threshold,case_id=filename or str(local))
    path=write_vti(Path(out)/"reference.vti",item,velocity_scale,velocity_offset)
    if export_only:return path
    return render_vti(path,out,source_label="NVIDIA / Wistron CFD reference",physical_u=verified_u,**kwargs)

def render_prediction(path,out,kind="prediction",export_only=False,**kwargs):
    with np.load(path,allow_pickle=False) as d:
        case=VoxelCase(d["x"],d[kind],d["mask"],d["bounds"],{})
    vti=write_vti(Path(out)/f"{kind}.vti",case)
    if export_only:return vti
    label="3D U-Net surrogate" if kind=="prediction" else "CFD reference (training grid)"
    return render_vti(vti,out,source_label=label,**kwargs)
