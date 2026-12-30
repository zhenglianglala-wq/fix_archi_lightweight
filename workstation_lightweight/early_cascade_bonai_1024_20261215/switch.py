"""Replace only the idle successor launcher after validating BONAI preflight."""
import fcntl, hashlib, json, os, subprocess, time
from pathlib import Path
root=Path('/home/sxzx409/roof_correction/lightweight')
old=root/'early_cascade_native_20261215'
new=root/'early_cascade_bonai_1024_20261215'
parent=root/'early_cascade_x_20261214/code/early_cascade_x/run_queue_early_cascade_x_gpu1.sh'
launcher=old/'code/queue_gpu1.sh'
target=new/'code/queue_gpu1.sh'
backup=old/'queue_before_bonai.sh.bak'
def check(test,why):
    if not test: raise RuntimeError(why)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def data(path):
    return json.loads(path.read_text())
def guard():
    for folder in [old,new]:
        check(not (folder/'queue.pid').exists() and not any((folder/'runs').iterdir()),'already started')
    check(sha(parent)=='e89eca6a25c49755adf4dd0f8fa545e367fe426aca75927bd58500fe226c5dcf','parent drift')
    check(f'exec bash "{launcher}"' in parent.read_text(),'wrong parent target')
    for pid,ticks,token in [(3206328,24540083,parent.name),(306582,34076381,'x3_flow_morph_cascade_hrnet18'),(3238362,24772922,'3206328:24540083')]:
        p=Path('/proc')/str(pid)
        stat=(p/'stat').read_text().split()
        check(stat[2] not in ('T','X','Z') and int(stat[21])==ticks and token.encode() in (p/'cmdline').read_bytes(),'process drift')
        if pid==306582: check(stat[3]=='3206328','X3 parent')
    check(Path('/proc/3206328/fd/255').samefile(parent) and Path('/proc/3206328/fdinfo/255').read_text().split()[1]=='5618','parent position')
    return dict(x3=306582,parent=3206328,crm=3238362,parent_sha=sha(parent),idle=True)
check(Path.cwd().resolve()==new,'wrong directory')
locks=[]
for folder in [old,new]:
    locks.append((folder/'queue.lock').open('a'))
    fcntl.flock(locks[-1],fcntl.LOCK_EX|fcntl.LOCK_NB)
pre=data(new/'preflight.json')
expected=data(new/'expected_sources.json')
actual={p.name:sha(p) for p in (new/'code').iterdir() if not p.name.startswith('.') and p.suffix in ('.sh','.py','.json')}
check(actual==expected==pre['sources'] and len(actual)==13,'new source drift')
check(sha(new/'native_manifest.json')==pre['external']=='281f92bceb4676c2eeda11acfb91f50ab6f3aaa88fef6adf293e21ad9ba83b4b','manifest')
for k,count in [('train',2412),('calib',288),('audit',288)]:
    s=pre['splits'][k]
    check(list(s)==['bonai'] and s['bonai']['pool']==count and s['bonai']['batch'][-2:]==[1024,1024],'splits')
check(pre['parameters']==dict(x4=14863582,x2=15931467,x1=11607583,x5=11808840),'parameters')
tests=(new/'logs/tests.log').read_text()
check('CPU preflight passed' in (new/'logs/preflight.log').read_text() and 'Ran 7 tests' in tests and '\nOK\n' in tests,'missing tests')
subprocess.run(['bash','-n',str(target)],check=True)
check(not launcher.is_symlink() and sha(launcher)==actual['queue_gpu1.sh']==data(old/'preflight.json')['sources']['queue_gpu1.sh'],'old launcher drift')
body=f'#!/usr/bin/env bash\nset -euo pipefail\nexec bash "{target}" "$@"\n'
subprocess.run(['bash','-n'],input=body,text=True,check=True)
if not backup.exists():
    with backup.open('xb') as f:
        f.write(launcher.read_bytes())
        f.flush()
        os.fsync(f.fileno())
check(sha(backup)==sha(launcher),'backup')
tmp=launcher.with_name('.pending_bonai')
with tmp.open('x') as f:
    f.write(body)
    f.flush()
    os.fsync(f.fileno())
tmp.chmod(launcher.stat().st_mode & 0o777)
before=guard()
check(sha(launcher)==sha(backup),'changed during staging')
os.replace(tmp,launcher)
check(launcher.read_text()==body,'readback')
after=guard()
proof=dict(before=before,after=after,backup=str(backup),prior_sha=sha(backup),launcher=str(launcher),dispatcher_sha=sha(launcher),target=str(target),target_sha=sha(target),order=['x4','x2','x1','x5'],splits=pre['splits'],parameters=pre['parameters'],when=time.time())
(new/'handoff_bonai.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(proof))
