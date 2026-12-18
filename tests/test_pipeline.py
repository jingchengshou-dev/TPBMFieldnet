"""Analytic fixtures for implementation tests. No study observations."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from tpbmfield.data import geometry, features, records
from tpbmfield.model import FieldNet, physical
from tpbmfield.objective import objective
from tpbmfield.predict import predict
from tpbmfield.train import main as train
from tools.prepare_mcx import convert
from tools.split_dev import partition
from tpbmfield.evaluate import main as evaluate


def source():
    return dict(direction=[0.,0.,1.],position_mm=[16.,16.,-2.],
                power_w=1.,radius_mm=10.,wavelength_nm=810.)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(3)

    def test_geometry_and_units(self):
        aff = np.array([[0,-1,0,16],[1,0,0,16],[0,0,1,0],[0,0,0,1]],dtype=float)
        g = geometry(dict(source(),direction=[0.,1.,0.]),aff)
        np.testing.assert_allclose(g,[0,0,-2,1,0,0,10])
        with self.assertRaises(ValueError):
            geometry(dict(source(),direction=[1,1,1]),aff)
        labs = np.array([[[0,1,2]]],dtype='u1')
        props = np.array([[0,0,0,1],[.1,1,.7,1.4],[.2,1,.6,1.3]],'f4')
        x,mu = features(torch.tensor(labs[None]),torch.tensor(props[None]),torch.tensor(g[None]))
        self.assertEqual(tuple(x.shape),(1,11,1,1,3))
        self.assertEqual(float(x[0,0,0,0,0]),0.)
        phi = torch.tensor([[[[[0.,3.,2.]]]]])
        roi = mu>0
        y = torch.log1p(phi/.001)
        loss,_ = objective(y,mu,roi,phi)
        self.assertLess(float(loss),1e-5)
        self.assertTrue(torch.allclose(physical(y),phi))
        q = np.array([[[0.,300.,400.]]],dtype='f4')
        data = dict(labels=labs,props=props,affine_mm=aff,roi_M1=labs==1)
        out,_ = convert(q,data,1.,'M1',3.,7e-7)
        np.testing.assert_allclose(out,phi[0,0].numpy(),rtol=1e-6)

    def test_no_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'manifest.jsonl'
            for k in ['subject','head','family','person']:
                a = dict(subject='a',head='a',family='a',person='a',id='one',split='train')
                b = dict(subject='b',head='b',family='b',person='b',id='two',split='dev')
                a['field'], b['field'] = 'a.npy','b.npy'
                b[k] = 'a'
                p.write_text(json.dumps(a)+'\n'+json.dumps(b))
                with self.assertRaises(ValueError):
                    records(p)

    def test_transitive_family_and_visit_split(self):
        x = [dict(subject=k,head=k,split='train') for k in 'abcd']
        x[0]['family'] = x[1]['family'] = 'f'
        x[1]['person'] = x[2]['person'] = 'p'
        a, b, c, d = [r['split'] for r in partition(x,.5,42)]
        self.assertEqual(a,b)
        self.assertEqual(b,c)
        self.assertNotEqual(c,d)

    def test_training_resume_prediction(self):
        self.assertEqual(sum(p.numel() for p in FieldNet().parameters()),9328417)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shape = (33,35,37)
            labels = np.ones(shape,dtype='u1')
            labels[0,:,:] = 0
            props = np.array([[0,0,0,1],[.01,2.,.9,1.3]],dtype='f4')
            src = source()
            rows = []
            for split in ['train','dev']:
                name = split+'.npz'
                np.savez(root/name,labels=labels,props=props,affine_mm=np.eye(4),roi_M1=labels>0)
                field = split+'.npy'
                np.save(root/field,labels.astype('f4')*.01)
                rows.append(dict(src,subject=split,id=split,head=name,field=field,
                                 target='M1',split=split))
            manifest = root/'manifest.jsonl'
            manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            config = json.loads((Path(__file__).parents[1]/'configs/base.json').read_text())
            config.update(epochs=1,widths=[8]*6,accumulate=2)
            (root/'config.json').write_text(json.dumps(config))
            out = root/'run'
            args = ['train',str(manifest),str(out),'--config',str(root/'config.json'),'--device','cpu']
            for flags in [[],['--resume']]:
                with patch('sys.argv',args+flags):
                    train()
            self.assertEqual(len((out/'metrics.jsonl').read_text().splitlines()),1)
            with patch('sys.argv',['evaluate',str(manifest),str(out/'best.pt'),
                                    str(out/'report.json'),'--device','cpu']):
                evaluate()
            self.assertEqual(len(json.loads((out/'report.json').read_text())['poses']),1)
            # Inference must work without masks or reference fields.
            np.savez(root/'head.npz',labels=labels,props=props,affine_mm=np.eye(4))
            predict(out/'best.pt',root/'head.npz',src,root/'output.npz')
            with np.load(root/'output.npz') as z:
                y = z['fluence_rate_per_w']
                self.assertEqual(y.shape,shape)
                self.assertTrue((y>=0).all() and (y[0]==0).all())
                np.testing.assert_allclose(z['absorption_per_w'],y*10,rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
