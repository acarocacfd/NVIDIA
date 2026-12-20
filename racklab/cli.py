"""Commands are separated so CPU-only preparation works without importing Torch."""
import argparse
from .data import parse_shape,prepare_official,prepare_demo

def main(argv=None):
    parser=argparse.ArgumentParser(description="RackLab: geometry-aware CFD surrogate")
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare",help="Download and cache official cases sequentially")
    p.add_argument("--out",default="data/official")
    p.add_argument("--shape",type=parse_shape,default=(128,24,16))
    p.add_argument("--ntrain",type=int,default=8);p.add_argument("--nval",type=int,default=2);p.add_argument("--ntest",type=int,default=2)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--threshold",type=float,default=.5);p.add_argument("--revision",default="main")
    p=sub.add_parser("demo",help="Create small analytic data fixture (not CFD)")
    p.add_argument("--out",default="data/demo");p.add_argument("--shape",type=parse_shape,default=(16,8,8))
    p=sub.add_parser("train",help="Train supervised 3D U-Net, evaluate held-out cases and mean-field baseline")
    p.add_argument("--manifest",required=True);p.add_argument("--out",default="runs/official")
    p.add_argument("--epochs",type=int,default=30);p.add_argument("--batch",type=int,default=2);p.add_argument("--width",type=int,default=16)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--allow-identical-inputs",action="store_true")
    p=sub.add_parser("infer",help="Predict from a cached geometry and checkpoint")
    p.add_argument("--checkpoint",required=True);p.add_argument("--case",required=True);p.add_argument("--out",required=True)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    def render_args(p):
        p.add_argument("--out",default="artifacts/render");p.add_argument("--x-start",type=float,default=12.)
        p.add_argument("--x-length",type=float,default=10.);p.add_argument("--streamlines",type=int,default=180)
        p.add_argument("--max-arrows",type=int,default=300);p.add_argument("--arrow-spacing",type=float,default=.40)
        p.add_argument("--arrow-length",type=float,default=.20);p.add_argument("--arrow-opacity",type=float,default=.60)
        p.add_argument("--image-size",type=int,nargs=2,default=(3840,2160));p.add_argument("--export-only",action="store_true")
    p=sub.add_parser("render",help="Visualize original source case or local VTU, not AI prediction")
    p.add_argument("--shape",type=parse_shape,default=(320,48,40))
    p.add_argument("--filename",default="datasets/test/internal_899.vtu");p.add_argument("--local")
    p.add_argument("--revision",default="main");p.add_argument("--threshold",type=float,default=.5)
    p.add_argument("--u-scale",type=float,nargs=3,default=(1.,1.,1.))
    p.add_argument("--u-offset",type=float,nargs=3,default=(0.,0.,0.))
    p.add_argument("--verified-u",action="store_true",help="Only assert if user verified the supplied affine transform against official stats")
    render_args(p)
    p=sub.add_parser("render-prediction",help="Visualize test result exported by training")
    p.add_argument("--input",required=True);p.add_argument("--kind",choices=["prediction","reference"],default="prediction")
    render_args(p)
    a=parser.parse_args(argv)
    if a.command=="prepare":
        print(prepare_official(a.out,a.shape,a.ntrain,a.nval,a.ntest,a.seed,a.threshold,a.revision))
    elif a.command=="demo":
        print(prepare_demo(a.out,a.shape))
    elif a.command=="train":
        from .train import train
        train(a.manifest,a.out,a.epochs,a.batch,a.width,a.seed,a.device,a.allow_identical_inputs)
    elif a.command=="infer":
        from .inference import infer
        print(infer(a.checkpoint,a.case,a.out,a.device))
    elif a.command in ("render","render-prediction"):
        from .visualize import render_official,render_prediction
        kws=dict(x_start=a.x_start,x_length=a.x_length,n_streamlines=a.streamlines,max_arrows=a.max_arrows,
                 arrow_spacing=a.arrow_spacing,arrow_length=a.arrow_length,arrow_opacity=a.arrow_opacity,size=tuple(a.image_size))
        if a.command=="render":
            result=render_official(a.out,a.shape,a.threshold,a.filename,a.local,a.revision,a.export_only,
                                   a.u_scale,a.u_offset,a.verified_u,**kws)
        else:
            result=render_prediction(a.input,a.out,a.kind,a.export_only,**kws)
        print(result)
