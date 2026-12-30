"""CPU contract tests. No external data or GPU access."""
from pathlib import Path
import tempfile, unittest, json
import torch
import numpy as np
from unittest.mock import patch
import native, train, scoring
from discovery import X5Discovery
from models_x import build_x_model

class Tests(unittest.TestCase):
    def test_bonai(self):
        self.assertEqual(native.TRAIN,{'bonai':2412})
        self.assertEqual(native.SIZES,{'bonai':1024})
        self.assertEqual(train.STEPS,151)
        with self.assertRaises(ValueError):
            native.NativeSet([], 'inria')

    def test_windows(self):
        for micro in (1,2,4):
            for ep in range(60):
                acc=0
                steps=[]
                order=[]
                for ids in native.plan(ep,micro):
                    order+=ids
                    self.assertTrue(all(0<=i<2412 for i in ids))
                    acc+=len(ids)
                    if acc>=16:
                        steps.append(acc)
                        acc=0
                self.assertEqual(sorted(order),list(range(2412)))
                self.assertEqual(steps,[16]*150)
                self.assertEqual(acc,12)

    def test_mean_gradient(self):
        for parts in ((4,4,4,4),(1,1,2,4,4),(4,4,2,2,2,2)):
            model=torch.nn.Linear(1,1,bias=False)
            opt=torch.optim.SGD(model.parameters(),lr=.1)
            old=model.weight.detach().clone()
            x=torch.arange(sum(parts),dtype=torch.float32).view(-1,1)/20
            for mb in x.split(parts):
                (model(mb).mean()*len(mb)/16).backward()
            train.step(model,opt,len(x))
            torch.testing.assert_close(model.weight,old-.1*x.mean(),rtol=1e-6,atol=1e-7)

    def test_cascades(self):
        for name in ('x1','x5','x4','x2'):
            torch.manual_seed(10)
            model=X5Discovery() if name=='x5' else build_x_model(name)
            print(name,model.count_infer_params(),model.backbone_info)
            self.assertLess(model.count_infer_params(),20_000_000)
            y=torch.zeros(1,1,64,64)
            y[...,5:25,10:44]=1
            b=dict(rgb=torch.rand(1,3,64,64),prior=torch.zeros_like(y),target=y,valid=torch.ones_like(y),
                   offset=torch.zeros(1,2,16,16),facade=torch.zeros(1,1,16,16),has_phys=torch.ones(1,1))
            loss=train.backward(model,b,torch.device('cpu'))
            self.assertTrue(torch.isfinite(loss))
            if name=='x5':
                self.assertGreater(model.discovery.roof.weight.grad.abs().sum(),0.)
                self.assertGreater(model.discovery.verify[-1].weight.grad.abs().sum(),0.)
            model.eval()
            with torch.no_grad():
                q=model.predict_prob(torch.rand(1,3,65,79),torch.zeros(1,1,65,79))[1]
                self.assertEqual(tuple(q.shape),(1,1,65,79))
                self.assertTrue(torch.isfinite(q).all())

    def test_neutral_start(self):
        a=build_x_model('x1').eval()
        b=X5Discovery().eval()
        miss=b.load_state_dict(a.state_dict(),strict=False)
        self.assertTrue(all(k.startswith('discovery.') for k in miss.missing_keys))
        rgb=torch.randn(1,3,96,96)
        mask=torch.zeros(1,1,96,96)
        mask[:,:,20:38,20:38]=1
        with torch.no_grad():
            x=a.predict_prob(rgb,mask)[1]
            y=b.predict_prob(rgb,mask)[1]
        torch.testing.assert_close(x,y,atol=0,rtol=0)

    def test_sweep_and_audit(self):
        rng=np.random.default_rng(71)
        sw=scoring.Sweep()
        samples=[]
        for mode in native.MODES5:
            prior,ref,valid=rng.random((3,64,64))>.5
            prior[:32]=False
            prob=rng.choice(scoring.LEVELS,size=ref.shape)
            if mode=='clean':
                prior=ref.copy()
                prob=ref.astype(np.float32)
            sw.push(mode,prior,prob,ref,valid)
            samples.append((prior,ref,valid,prob))
        rule=sw.best()
        scores=[scoring.iou(scoring.counts(scoring.rule_mask(p,z,rule),p,r,v,False))
                for p,r,v,z in samples]
        self.assertAlmostEqual(np.mean(scores[:4]),rule['iou'])
        self.assertEqual(rule['clean'],1.)
        class Loader(list):
            @property
            def dataset(self):return self
        items=Loader()
        for mode,(p,r,v,z) in zip(native.MODES5,samples):
            items.append(dict(rgb=torch.rand(1,3,64,64),target=torch.tensor(r)[None,None].float(),
                  prior=torch.tensor(p)[None,None].float(),valid=torch.tensor(v)[None,None].float(),
                  mode=[mode],source=['synthetic'],group=['unit'],seed=[1],instances=torch.tensor(r)[None].int()))
        initial=np.mean([scoring.iou(scoring.counts(p,p,r,v,False)) for p,r,v,z in samples[:4]])
        with tempfile.TemporaryDirectory() as tmp,patch.dict(scoring.INPUTS,dict(dummy=initial)):
            result=scoring.audit(X5Discovery().eval(),'dummy',items,rule,Path(tmp),torch.device('cpu'))
            json.dumps(result,allow_nan=False)
            self.assertIn('omitted',result['calibrated']['by_mode']['missing'])

    def test_metric(self):
        inst=np.array([[0,1,1],[2,2,0]],np.int32)
        got=scoring.coverage(inst,inst==2,np.array([[0,1,0],[1,1,0]],bool),inst>=0)
        self.assertEqual(got,dict(omitted=1,recovered_half=1))

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
