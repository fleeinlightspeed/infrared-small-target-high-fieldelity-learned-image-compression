"""Supervise byte risk on training input prefixes. Uses no target masks or test files."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from action_bank import apply_moves
from base import DEVICE, Model, sha
from dynamic_codec import Options, make_plan, make_scene, make_table, select
from dynamic_policy import initial_input, load_actor
from pack import Coder
from policy_data import partitions, train_images
from response_codec import load_actor as load_teacher
from response_policy import indicators
from template_world import load_templates


@torch.no_grad()
def run(a):
    groups = partitions()
    names = groups['train'][:a.count]
    assert not set(names)&set(groups['test']+groups['val'])
    spec = next(r for r in json.loads(a.manifest.read_text()) if r['name']=='C16')
    for k in ('weights','templates','world_weights'):
        assert sha(Path(spec[k]).read_bytes())==spec[k+'_sha256']
    teacher = load_teacher(spec['weights'],DEVICE)
    policy = load_actor(a.student,DEVICE)
    aux = load_templates(spec['templates'],spec['world_weights'],DEVICE)
    for f in [a.out,a.out/'items',a.out/'features']:
        f.mkdir(exist_ok=True)
    cfg = dict(names=names,fit=names[:583],hold=names[583:],teacher=spec['weights_sha256'],
               student=sha(a.student.read_bytes()),manifest=sha(a.manifest.read_bytes()),
               source={Path(p).name:sha(Path(p).read_bytes()) for p in
                       [__file__,*[sys.modules[k].__file__ for k in
                        ('dynamic_policy','dynamic_codec','response_policy','template_world','pack','coder')]]})
    meta = a.out/'config.json'
    if meta.is_file():
        assert json.loads(meta.read_text())==cfg
    else:
        meta.write_text(json.dumps(cfg,indent=1))
    model = Model('L')
    coder = Coder(model)
    db = train_images()
    start = time.monotonic()
    count = over = 0
    for i,name in enumerate(names):
        file = a.out/'items'/(Path(name).stem+'.json')
        xfile = a.out/'features'/(Path(name).stem+'.pt')
        if file.is_file() and xfile.is_file():
            row = json.loads(file.read_text())
        else:
            scene = make_scene(model,coder,*db.read([name]))
            obs = make_table(model.net,scene,Options(),aux)
            base = scene.packet
            row = dict(name=name,size=len(base),sha=sha(base),prefix=[])
            index = {}
            # Vary which network supplies short and long samples. Re-use repeated packets.
            for mode,actor,steps in [('teacher',teacher,16 if i%2 else 32),
                                     ('dynamic',policy,32 if i%2 else 16)]:
                opts = Options(mode=mode,steps=steps)
                history,form,_ = make_plan(obs,actor,opts)
                paths = indicators(history,len(obs.ids[0]))[:,0,0]
                chosen,_ = select(history,paths,form,obs.distortion.initial[0],opts)
                length = int(paths[-1].sum())
                if not length:
                    continue
                chosen = min(length,chosen)
                selected = {1,max(1,length//2),length,chosen,chosen-1,chosen+1}
                # Include a prefix close to the predicted rate boundary.
                selected.add(min(range(1,length+1),key=lambda j:abs(float(history[j-1].spent))))
                for n in sorted(selected & set(range(1,length+1))):
                    used = paths[n-1]
                    ix = tuple(used.nonzero().flatten().tolist())
                    assert len(ix)==n
                    if ix not in index:
                        q = apply_moves(scene.state.q,dict(ids=obs.ids,delta=obs.delta),used[None])
                        packet = coder.encode(q,scene.r)
                        if i%64==0 and n==chosen:
                            dq,dz,*_ = coder.decode(packet)
                            assert dq.equal(q) and dz.equal(scene.r)
                        item = dict(columns=ix,pred_bits=float(history[n-1].spent),size=len(packet),
                                    sha=sha(packet),source=mode,steps=steps,endpoint=n==chosen)
                        index[ix] = item
                        row['prefix'].append(item)
                    elif n==chosen:
                        index[ix]['endpoint'] = True
            x,_ = initial_input(obs,16)
            torch.save(dict(x=x[0].cpu(),rate=obs.rate[0].cpu(),ids=obs.ids[0].cpu()),
                       xfile.with_suffix('.tmp'))
            xfile.with_suffix('.tmp').replace(xfile)
            row['features'] = sha(xfile.read_bytes())
            file.with_suffix('.tmp').write_text(json.dumps(row,allow_nan=False))
            file.with_suffix('.tmp').replace(file)
        count += len(row['prefix'])
        over += sum(r['size']>row['size'] for r in row['prefix'])
        if i%24==0 or i+1==len(names):
            print(i+1,len(names),'prefixes',count,'over',over,'seconds',round(time.monotonic()-start,2),
                  flush=True)
    records = [json.loads((a.out/'items'/(Path(n).stem+'.json')).read_text()) for n in names]
    (a.out/'records.json').write_text(json.dumps(records))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('overnight-1227/frozen.json'))
    p.add_argument('--student',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,default=647)
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run(p.parse_args())
