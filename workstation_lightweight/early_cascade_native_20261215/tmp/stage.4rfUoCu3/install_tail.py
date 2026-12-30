"""Guarded handoff for the unexecuted X4/X2 portion of the 2026-12-14 serial queue."""
import argparse, hashlib, json, os, subprocess, time, tempfile
from pathlib import Path

BASE=Path('/home/sxzx409/roof_correction/lightweight')
OLD=BASE/'early_cascade_x_20261214'
NEW=BASE/'early_cascade_native_20261215'
QUEUE=OLD/'code/early_cascade_x/run_queue_early_cascade_x_gpu1.sh'
LAUNCH=NEW/'code/queue_gpu1.sh'
ORIGINAL='b0e8163fc678f2566003d42466c533b0348f7c583d5168cfacc408630efd907d'
POS=5618
OFFSET=5619

def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def render(raw,command):
    require(len(raw)==6793 and raw[POS:OFFSET]==b'\n' and raw[OFFSET:].startswith(b'# 3. X4:'),'offset mismatch')
    suffix=('# 3. Native X4, X2, X1, X5. Same queue PID keeps downstream CRM waiting.\n'
            'exec bash "'+str(command)+'"\nexit 1\n#').encode()
    require(len(suffix)<len(raw)-OFFSET,'oversized command')
    changed=raw[:OFFSET]+suffix.ljust(len(raw)-OFFSET-1,b' ')+b'\n'
    subprocess.run(['bash','-n'],input=changed,check=True)
    return changed

def write_tail(fd,raw,changed):
    require(os.pread(fd,len(raw)+1,0)==raw,'file drift')
    require(len(raw)==len(changed) and raw[:OFFSET]==changed[:OFFSET],'prefix or size change')
    try:
        n=os.pwrite(fd,changed[OFFSET:],OFFSET)
        require(n==len(raw)-OFFSET,'short write')
        os.fsync(fd)
        require(os.pread(fd,len(raw)+1,0)==changed,'readback failed')
    except Exception:
        os.pwrite(fd,raw[OFFSET:],OFFSET)
        os.fsync(fd)
        raise

def live(pid,ticks):
    p=Path('/proc')/str(pid)
    fields=(p/'stat').read_text().split()
    require(int(fields[21])==ticks and fields[2] not in ('Z','X','T'),'pid has changed')
    return int(fields[3]),(p/'cmdline').read_bytes().split(b'\0')

def guard(fd):
    parent,cmd=live(306582,34076381)
    require(parent==3206328 and b'x3' in cmd and b'x3_flow_morph_cascade_hrnet18' in cmd,'X3 not running')
    _,shell=live(3206328,24540083)
    require(any(t.endswith(QUEUE.name.encode()) for t in shell),'unexpected bash')
    _,crm=live(3238362,24772922)
    require(b'3206328:24540083' in crm,'CRM dependency mismatch')
    desc=Path('/proc/3206328/fd/255')
    require(desc.samefile(QUEUE) and os.path.samestat(os.fstat(fd),desc.stat()),'wrong script inode')
    pos=int((Path('/proc/3206328/fdinfo/255').read_text().splitlines()[0]).split()[1])
    require(pos==POS,'script moved')
    require(not any(p.name.startswith(('x4_','x2_')) for p in (OLD/'runs').iterdir()),'old successors already started')
    return dict(offset=pos,inode=desc.stat().st_ino,parent=parent,x3=306582,crm=3238362)

def install():
    require(Path.cwd().resolve()==NEW and not (NEW/'queue.pid').exists(),'wrong root or duplicate launch')
    pre=json.loads((NEW/'preflight.json').read_text())
    files={p.name:sha(p.read_bytes()) for p in (NEW/'code').iterdir() if p.suffix in ('.py','.sh','.json') and not p.name.startswith('.')}
    require(len(files)==13 and files==pre['sources'],'preflight source drift')
    require(pre['external']==sha((NEW/'native_manifest.json').read_bytes()),'manifest drift')
    require('CPU preflight passed' in (NEW/'logs/preflight.log').read_text(),'missing preflight')
    require((NEW/'logs/tests.log').read_text().strip().endswith('OK') or '\nOK\n' in (NEW/'logs/tests.log').read_text(),'missing tests')
    subprocess.run(['bash','-n',str(LAUNCH)],check=True)
    raw=QUEUE.read_bytes()
    require(sha(raw)==ORIGINAL,'unexpected original hash')
    changed=render(raw,LAUNCH)
    backup=NEW/'queue_before_native.sh.bak'
    if not backup.exists():
        with backup.open('xb') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
    require(backup.read_bytes()==raw,'backup mismatch')
    fd=os.open(QUEUE,os.O_RDWR|os.O_NOFOLLOW)
    try:
        before=guard(fd)
        write_tail(fd,raw,changed)
        after=guard(fd)
    finally:
        os.close(fd)
    proof=dict(before=before,after=after,sha_before=sha(raw),sha_after=sha(changed),
               untouched_prefix=OFFSET,prefix_sha=sha(raw[:OFFSET]),length=len(raw),
               launch=str(LAUNCH),order=['x4','x2','x1','x5'],verified=time.time())
    (NEW/'handoff.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))

def simulate():
    # Local mock contains no real trainer, data paths, GPU calls or process signals.
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as name:
        root=Path(name).resolve()
        q=root/'mock.sh'
        target=root/'new.sh'
        target.write_text('echo "$$ native" > result\n')
        head=b'#!/usr/bin/env bash\nset -euo pipefail\nrun_with_bs_fallback(){ touch ready; while [[ ! -e go ]]; do sleep .05; done; }\n#'
        end=b'\nrun_with_bs_fallback x3 \\' + b'\n  --lr 1.5e-4\n'
        raw=head.ljust(POS-len(end),b' ')+end+b'\n# 3. X4: old\necho stale > result\n'
        raw=raw.ljust(6792,b' ')+b'\n'
        q.write_bytes(raw)
        proc=subprocess.Popen(['bash',str(q)],cwd=root)
        try:
            for _ in range(300):
                if (root/'ready').exists():break
                time.sleep(.02)
            require((root/'ready').exists(),'mock not ready')
            info=Path('/proc')/str(proc.pid)/'fdinfo/255'
            if info.exists():
                print(info.read_text())
                require(int(info.read_text().splitlines()[0].split()[1])==POS,'mock script offset')
            with q.open('r+b') as stream:
                write_tail(stream.fileno(),raw,render(raw,target))
        finally:
            (root/'go').touch()
            proc.wait(timeout=10)
        require((root/'result').read_text().strip()==f'{proc.pid} native','wrong successor')
        print('PASS mock handoff: same PID, untouched prefix, old tail skipped')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--commit',action='store_true')
    install() if ap.parse_args().commit else simulate()
