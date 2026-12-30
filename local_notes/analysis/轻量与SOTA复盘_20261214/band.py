from pathlib import Path
import numpy as np,sys,json,re,hashlib,subprocess
from scipy.ndimage import distance_transform_cdt
D=Path(__file__).resolve().parent
R=D/'replay'
sys.path.insert(0,str(next((D/'raw/roof_correction/lightweight').glob('roof_light_iou76_r*/code/light_correction'))))
from mild_corrupt import MODES,corrupt_mild_85
g=json.load(open(R/'partition.json'))['audit_groups']
recs=[(i,r) for i,r in enumerate(json.load(open(R/'manifest.json'))['splits']['validation']) if r['group'] in g and r['group']!='L18_107040_219552']
assert len(recs)==288
paths=[r['cache_file'] for i,r in recs if not (R/r['cache_file']).exists()]
if paths and '--fetch' in sys.argv:
 assert all(re.fullmatch(r'validation/[a-z0-9A-Z_.-]+\.npz',p) for p in paths)
 with (R/'audit_masks.tar.gz').open('wb') as fo:
  subprocess.run(['ssh','sxzx','cd /run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1 && tar czf - '+' '.join(paths)],stdout=fo,check=True)
 subprocess.run(['tar','xzf',str(R/'audit_masks.tar.gz'),'-C',str(R)],check=True)
def dist(x,err):
 if not x.any() or x.all():return np.full(int(err.sum()),9999)
 return distance_transform_cdt(x,metric='chessboard')[err]
K=[0,4,8,16,32,64]
A={m:np.zeros((len(K),3),np.int64) for m in MODES}
groups={}
with (D/'band_by_image.jsonl').open('w') as log:
 for i,r in recs:
  p=R/r['cache_file']; assert hashlib.sha256(p.read_bytes()).hexdigest()==r['cache_sha256']
  with np.load(p) as a:
   inst=a['instances'];v=a['valid'].astype(bool);ref=inst>0;assert inst.shape==(1024,1024)
  for j,m in enumerate(MODES):
   seed=20261202+777+i*1009+9000001+j*101
   prior,events=corrupt_mild_85(inst,v,np.random.default_rng(seed),m)
   prior=prior>=0.5
   tp=int((ref&prior&v).sum())
   dfp=dist(prior,prior&~ref&v)
   dfn=dist(~prior,~prior&ref&v)
   fp=len(dfp);fn=len(dfn)
   scores=np.array([[tp+int((dfn<=k).sum()),int((dfp>k).sum()),int((dfn>k).sum())] for k in K])
   A[m]+=scores
   print(json.dumps(dict(image=r['image'],group=r['group'],mode=m,seed=seed,events=len(events),tp=tp,fp=fp,fn=fn,fp_far8=int(scores[2,1]),fn_far8=int(scores[2,2]))),file=log)
out={}
for j,m in enumerate(MODES):
 a=A[m];tp,fp,fn=map(int,a[0]);base=tp/(tp+fp+fn)
 assert abs(base-[.74952,.753151,.748142,.760853][j])<1e-6
 out[m]=dict(tp=tp,fp=fp,fn=fn,only_add=(tp+fn)/(tp+fp+fn),only_delete=tp/(tp+fn),band={str(k):float(x[0]/sum(x)) for k,x in zip(K,a)},fn_far8=int(a[2,2]),fp_far8=int(a[2,1]))
out['mean']={'band':{str(k):np.mean([out[m]['band'][str(k)] for m in MODES]) for k in K},**{s:np.mean([out[m][s] for m in MODES]) for s in ['only_add','only_delete']}}
(D/'band_ceiling.json').write_text(json.dumps(out,indent=2))
print(out)
