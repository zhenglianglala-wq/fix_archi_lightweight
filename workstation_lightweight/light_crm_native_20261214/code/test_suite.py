"""Local functional tests. No GPU access or formal training."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from native import schedule, TRAIN, SIZES, MODES5
import scoring
import train
from model import CRMCorrector


class Tests(unittest.TestCase):
    def test_schedule(self):
        for epoch in (0,1,10,80):
            order=schedule({},epoch)
            n=steps=0
            for ds in SIZES:
                self.assertEqual(order.count(ds)*(4 if ds=='whu' else 1),TRAIN[ds])
            for ds in order:
                n+=4 if ds=='whu' else 1
                self.assertLessEqual(n,16)
                if n==16:
                    steps+=1
                    n=0
            self.assertEqual((steps,n),(300,12))
        self.assertEqual(train.STEPS,301)
        self.assertEqual(train.lr_factor(301*100),.05)

    def test_promotion(self):
        good = dict(passed=True,macro=.80)
        self.assertFalse(train.wins(dict(passed=False,macro=.95),good))
        self.assertTrue(train.wins(dict(passed=True,macro=.81),good))
        self.assertFalse(train.wins(good,good))
        self.assertEqual(train.specs('C1_center',dict(grid='zero'))['grid'],'center')

    def test_grid(self):
        rng=np.random.default_rng(12)
        sweep=scoring.Sweep()
        records=[]
        for m in MODES5:
            prior,ref,valid=rng.random((3,32,32))>.35
            p=rng.choice(scoring.LEVELS,size=ref.shape)
            if m=='clean':
                prior=ref.copy()
                p=ref.astype(np.float32)
            sweep.push(m,prior,p,ref,valid)
            records.append((prior,ref,valid,p))
        chosen=sweep.best()
        def score(a,k):
            values=[]
            for prior,ref,valid,p in records:
                pred=scoring.rule_mask(prior,p,dict(add=a,keep=k))
                values.append(scoring.iou(scoring.counts(pred,prior,ref,valid,False)))
            return np.mean(values[:-1])
        self.assertAlmostEqual(chosen['iou'],max(score(a/20,k/20) for a in range(10,20) for k in range(1,11)))
        self.assertAlmostEqual(chosen['iou'],score(chosen['add'],chosen['keep']))

    def test_trainer(self):
        torch.manual_seed(8)
        batch=[]
        for m in MODES5:
            y=(torch.rand(1,1,64,64)>.6).float()
            p=y if m=='clean' else torch.zeros_like(y)
            batch.append(dict(rgb=torch.rand(1,3,64,64),prior=p,target=y,valid=torch.ones_like(y),
                         source=['sample'],mode=[m],group=['group'],seed=[10]))
        class Loader(list):
            @property
            def dataset(self):return self
        cpu=torch.device('cpu')
        loader=Loader(batch)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with patch.object(train,'training',return_value=loader),patch.object(train,'STEPS',1), \
                 patch.object(train,'TRAIN',dict(synthetic=5)),patch.object(train,'evaluate_loaders',return_value={'test':loader}), \
                 patch.object(train,'MIN_EPOCHS',2),patch.object(train,'PATIENCE',1),patch.object(train,'MIN_GAIN',2):
                a=(folder,dict(train={},calib={}),train.BASE,cpu,{'test':1})
                model,best=train.train(*a)
                res,best2=train.train(*a)
                self.assertEqual(best,best2)
                self.assertTrue(all(torch.equal(v,res.state_dict()[k]) for k,v in model.state_dict().items()))
            with patch.dict(scoring.INPUTS,dict(test=0.)):
                row=scoring.audit(model,'test',loader,{'add':.55,'keep':.45},folder,cpu)
                self.assertEqual(len(row['panels']),10)
                json.dumps(row,allow_nan=False)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
