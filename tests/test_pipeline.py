import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from racklab.data import (PointCase, voxelize, demo_point_case, save_case,load_case,
                          prepare_demo,select_cases,read_vtu,FEATURES,parse_shape)
from racklab.train import load_split,audit_geometry,train_statistics,mean_field,metrics
from racklab.visualize import write_vti,arrow_indices

class GeometryTests(unittest.TestCase):
    def test_geometry_and_labels_separate(self):
        c=demo_point_case(2)
        q=voxelize(c,(12,8,8),chunk=51)
        self.assertEqual(q.x.shape,(len(FEATURES),12,8,8))
        self.assertEqual(q.y.shape,(5,12,8,8))
        self.assertTrue(q.mask.any())
        self.assertTrue(np.all(q.y[:,~q.mask]==0))
        # Removing target labels cannot change geometry features.
        y=c.fields.copy();y[:50]=np.nan
        q2=voxelize(PointCase(c.xyz,c.wall,c.valid,y,c.bounds),(12,8,8),chunk=73)
        np.testing.assert_allclose(q.x,q2.x,rtol=1e-6,atol=1e-6)
        self.assertTrue(np.all(q2.mask<=q.mask))
    def test_original_mask_not_ignored(self):
        xyz=np.array([[.25,.25,.25],[.75,.75,.75]])
        c=PointCase(xyz,np.array([1.,10.]),np.array([True,False]),np.array([[1,2,3,4,5],[99]*5]),np.array([[0.,1.]]*3))
        q=voxelize(c,(2,2,2))
        self.assertEqual(q.mask.sum(),1)
        np.testing.assert_array_equal(q.y[:,0,0,0],[1,2,3,4,5])
        self.assertFalse(q.mask[1,1,1]);self.assertEqual(q.x[2,1,1,1],0)
    def test_wall_distance_discriminates(self):
        c=demo_point_case(1)
        a=voxelize(c,(12,8,8))
        b=voxelize(PointCase(c.xyz,c.wall+1,c.valid,c.fields,c.bounds),(12,8,8))
        self.assertNotEqual(a.meta["fingerprint"],b.meta["fingerprint"])
    def test_no_valid_raises(self):
        c=demo_point_case(1)
        with self.assertRaises(ValueError):
            voxelize(PointCase(c.xyz,c.wall,np.zeros_like(c.valid),c.fields,c.bounds))
    def test_shape_split(self):
        self.assertEqual(parse_shape("128x24x16"),(128,24,16))
        with self.assertRaises(ValueError):parse_shape("11x24x16")
        train=[f"a{i}" for i in range(15)];test=[f"b{i}" for i in range(6)]
        s=select_cases(train,test,8,2,2)
        self.assertEqual(s,select_cases(train,test,8,2,2))
        self.assertEqual(len(set(s["train"]+s["val"]+s["test"])),12)
        self.assertTrue(set(s["test"])<=set(test))
    def test_cache_and_train_stats(self):
        with tempfile.TemporaryDirectory() as temp:
            manifest=prepare_demo(temp)
            meta,cs=load_split(manifest)
            self.assertEqual(len(cs["train"]),4)
            self.assertFalse(audit_geometry(cs)["all_input_identical"])
            mu,sig=train_statistics(cs["train"])
            expected=np.concatenate([c.y[:,c.mask] for c in cs["train"]],axis=1).astype(np.float64)
            np.testing.assert_allclose(mu,expected.mean(axis=1),rtol=1e-5)
            np.testing.assert_allclose(sig,expected.std(axis=1),rtol=1e-4)
            pred=mean_field(cs["train"],mu)
            self.assertTrue(np.isfinite(pred).all())
            self.assertEqual(metrics(cs["test"][0].y,cs["test"][0])["T"]["mae"],0)
    def test_arrow_sampling(self):
        pts=np.array([[0.,0,0],[.5,0,0],[1.,0,0],[1.5,0,0],[2.,0,0]])
        lines=np.array([5,0,1,2,3,4])
        ids=arrow_indices(lines,pts,.35,3)
        self.assertTrue(0<len(ids)<=3)
        self.assertTrue(np.all(ids<len(pts)))

@unittest.skipUnless(importlib.util.find_spec("vtkmodules"),"VTK not installed")
class NativeVTKTests(unittest.TestCase):
    def test_extensionless_vtu_and_vti(self):
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid
        from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridWriter,vtkXMLImageDataReader
        from vtkmodules.util.numpy_support import numpy_to_vtk,vtk_to_numpy
        from vtkmodules.util.vtkConstants import VTK_VERTEX
        c=demo_point_case(2,(12,8,8))
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"case.vtu"; blob=Path(temp)/"extensionless_blob"
            pts=vtkPoints();pts.SetData(numpy_to_vtk(c.xyz,deep=True))
            vtkgrid=vtkUnstructuredGrid();vtkgrid.SetPoints(pts)
            for i in range(len(c.xyz)):vtkgrid.InsertNextCell(VTK_VERTEX,1,[i])
            for name,arr in [("T",c.fields[:,0]),("p",c.fields[:,1]),("U",c.fields[:,2:]),
                             ("wallDistance",c.wall),("vtkValidPointMask",c.valid.astype(np.uint8))]:
                a=numpy_to_vtk(np.ascontiguousarray(arr),deep=True);a.SetName(name)
                vtkgrid.GetPointData().AddArray(a)
            w=vtkXMLUnstructuredGridWriter();w.SetFileName(str(p));w.SetInputData(vtkgrid)
            self.assertEqual(w.Write(),1);p.rename(blob)
            loaded=read_vtu(blob)
            np.testing.assert_array_equal(loaded.valid,c.valid)
            np.testing.assert_allclose(loaded.fields,c.fields)
            q=voxelize(loaded,(12,8,8))
            path=write_vti(Path(temp)/"out.vti",q)
            r=vtkXMLImageDataReader();r.SetFileName(str(path));r.Update()
            result=r.GetOutput()
            self.assertEqual(result.GetNumberOfCells(),np.prod(q.mask.shape))
            arr=vtk_to_numpy(result.GetCellData().GetArray("T"))
            np.testing.assert_allclose(arr,q.y[0].ravel(order="F"))

@unittest.skipUnless(importlib.util.find_spec("torch"),"Torch not installed")
class TorchTests(unittest.TestCase):
    def test_forward_and_train_infer(self):
        import torch
        from racklab.model import UNet3D
        from racklab.train import train
        from racklab.inference import infer
        torch.set_num_threads(1)
        model=UNet3D(4)
        x=torch.ones(1,len(FEATURES),8,8,8)
        self.assertEqual(tuple(model(x).shape),(1,5,8,8,8))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            manifest=prepare_demo(root/"data",(8,8,8))
            report=train(manifest,root/"run",epochs=1,batch=2,width=4,device_arg="cpu")
            self.assertIn("surrogate",report["macro_case_average"])
            p=infer(root/"run/model.pt",root/"data/cases/demo_0.npz",root/"result.npz","cpu")
            self.assertTrue(p.exists())
            with np.load(p) as z:self.assertTrue(np.isfinite(z["prediction"]).all())

if __name__=="__main__":unittest.main()
