"""Cache original training scenes for closed-loop endpoint rewards, excluding test and val."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from action_bank import regions
from base import DEVICE, Model, sha
from dynamic_codec import Options, make_scene, make_table
from pack import Coder
from policy_data import label, partitions, train_images, train_labels
from search import luma
from template_world import load_templates


@torch.no_grad()
def run(a):
    split = partitions()
    names = split['train']
    bank = json.loads((a.bank/'config.json').read_text())
    assert names==bank['names']==bank['fit']+bank['hold'] and len(names)==647
    assert not set(names)&set(split['test']+split['val'])
    spec = next(k for k in json.loads(a.manifest.read_text()) if k['name']=='C16')
    for k in ('templates','world_weights'):
        assert sha(Path(spec[k]).read_bytes())==spec[k+'_sha256']
    observed = json.loads(a.lengths.read_text())
    assert [r['name'] for r in observed]==names
    model,db = Model('L'),train_images()
    coder = Coder(model)
    aux = load_templates(spec['templates'],spec['world_weights'],DEVICE)
    labels = train_labels(a.masks)
    meta = dict(fit=bank['fit'],hold=bank['hold'],lengths=sha(a.lengths.read_bytes()),
                bank=sha((a.bank/'hashes.json').read_bytes()),manifest=sha(a.manifest.read_bytes()),
                source={Path(f).name:sha(Path(f).read_bytes()) for f in [__file__,*[
                    sys.modules[k].__file__ for k in ('base','dynamic_codec','dynamic_geometry',
                                                      'policy_data','template_world','pack')]]})
    (a.out/'state').mkdir(exist_ok=True,parents=True)
    path = a.out/'config.json'
    if path.exists():
        assert json.loads(path.read_text())==meta
    else:
        path.write_text(json.dumps(meta,indent=1))
    begin = time.monotonic()
    hashes = {}
    for i,name in enumerate(names):
        file = a.out/'state'/(Path(name).stem+'.pt')
        if not file.is_file():
            x,core,box = db.read([name])
            scene = make_scene(model,coder,x,core,box)
            obs = make_table(model.net,scene,Options(),aux)
            assert len(scene.packet)==observed[i]['size'] and sha(scene.packet)==observed[i]['sha']
            data = torch.load(a.bank/'train'/file.name,weights_only=True,map_location=DEVICE)
            for k in ('ids','delta','valid'):
                assert data[k].equal(getattr(obs,k)[0]),(name,k)
            torch.testing.assert_close(data['est_rate'],obs.rate[0],rtol=1e-5,atol=1e-5)
            torch.testing.assert_close(data['initial'],obs.distortion.initial[0],rtol=1e-5,atol=.001)
            target = label(labels,name)
            assert data['gt_area'].item()==target.sum().item()
            entry = dict(q=scene.state.q[0].short(),r=scene.r[0].short(),h=scene.h[0],
                         src=luma(x)[0],masks=regions(scene.state)[0,:3].bool(),gt=target[0,0],
                         size=torch.tensor(len(scene.packet)))
            torch.save({k:v.cpu().contiguous().clone() for k,v in entry.items()},file.with_suffix('.tmp'))
            file.with_suffix('.tmp').replace(file)
        hashes[file.name] = sha(file.read_bytes())
        if i%64==0 or i+1==len(names):
            print(i+1,len(names),name,round(time.monotonic()-begin,2),flush=True)
    (a.out/'hashes.json').write_text(json.dumps(hashes,indent=1))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bank',type=Path,default=Path('dynamic-1227/wide'))
    p.add_argument('--lengths',type=Path,default=Path('dynamic-1227/rate/records.json'))
    p.add_argument('--manifest',type=Path,default=Path('overnight-1227/frozen.json'))
    p.add_argument('--masks',type=Path,default=Path('overnight-1227/masks'))
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    run(p.parse_args())
