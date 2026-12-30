"""Build an isolated BONAI-only suite from the immutable native X package."""
from pathlib import Path
import hashlib,sys,subprocess
base,dest=map(Path,sys.argv[1:3])
dest.mkdir(parents=True,exist_ok=True)
for p in base.iterdir():
    if p.name.startswith('.') or p.suffix not in ('.json','.py','.sh'):
        continue
    s=p.read_text()
    if p.name=='native.py':
        s=s.replace('dict(bonai=1024, whu=512, inria=1024)','dict(bonai=1024)').replace('dict(bonai=2412, whu=1600, inria=800)','dict(bonai=2412)').replace('dict(bonai=.752916, whu=.747678, inria=.767456)','dict(bonai=.752916)')
        s=s.replace('95a7b600b43e2ca76de2dcce77ea8c0db3ca23f5338c0c7d510f20a23907eed0','281f92bceb4676c2eeda11acfb91f50ab6f3aaa88fef6adf293e21ad9ba83b4b')
        s=s.replace("    data = checked(cache", """    if ext.get('scope')!='bonai_only_disable_whu_inria' or any(ext[k] for k in ('whu_train','inria_train','whu_val','inria_val')):
        raise ValueError('BONAI only')
    data = checked(cache""")
        s=s[:s.index("        for ds in ('whu','inria'):")]+"""    for ds, counts in dict(bonai=[2412,288,288]).items():
"""+s[s.index('        ids = set()'):]
        s=s.replace('        self.ds, self.epoch = ds, epoch',"""        if ds!='bonai':
            raise ValueError('BONAI only')
        self.ds, self.epoch = ds, epoch""")
        s=s.replace('except the last three','except the last three')
    elif p.name=='tests.py':
        s=s.replace('range(4812)','range(2412)').replace('[16]*300','[16]*150')
        s=s.replace("self.assertEqual(len({int(i>=2412)+int(i>=4012) for i in ids}),1)","self.assertTrue(all(0<=i<2412 for i in ids))")
        s=s.replace('    def test_windows(self):',"""    def test_bonai(self):
        self.assertEqual(native.TRAIN,{'bonai':2412})
        self.assertEqual(native.SIZES,{'bonai':1024})
        self.assertEqual(train.STEPS,151)
        with self.assertRaises(ValueError):
            native.NativeSet([], 'inria')

    def test_windows(self):""")
    elif p.name=='train.py':
        s=s.replace('full_windows=300,tail_samples=12','full_windows=sum(TRAIN.values())//ACCUM,tail_samples=sum(TRAIN.values())%ACCUM').replace('micro512=4','bonai_only=True').replace('for r in reports.values())/3','for r in reports.values())/len(reports)')
    target=dest/p.name
    if target.exists() and target.read_text()!=s: raise ValueError(target)
    target.write_text(s)
print('BONAI-only sources', len(list(dest.glob('*.py'))))
