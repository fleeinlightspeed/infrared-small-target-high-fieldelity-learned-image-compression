"""Training-only paired template and single-symbol observations for one actor call."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from action_bank import regions, probes, quadratic
from base import DEVICE, Model, sha
from impulse import channel_header_bits, pack_support
from policy_data import partitions, train_images, train_labels, label
from response_codec import Options
from seq_reinforce import prepare
from template_world import load_templates, template_state


def write(data, path):
    assert all(v.isfinite().all() for v in data.values())
    temp = path.with_suffix('.tmp')
    torch.save({k:v.detach().cpu().contiguous().clone() for k,v in data.items()},temp)
    temp.replace(path)


@torch.no_grad()
def run(a):
    names = partitions()
    train = names['train'][:a.count]
    assert not set(names['test']) & set(train) and 0<len(train)<=647
    assert sha(a.manifest.read_bytes())=='5079b32ddbe6e76baf05be0e46d07f9d5a9c0937bbd71cd71a8407e137ba940b'
    row = next(r for r in json.loads(a.manifest.read_text()) if r['name']=='C16')
    for key in ('templates','world_weights'):
        assert sha(Path(row[key]).read_bytes())==row[key+'_sha256']
    templates = load_templates(row['templates'],row['world_weights'],DEVICE)
    opts = Options(**dict(row['config'],direct=a.direct,saving=a.saving))
    source = [__file__, *[sys.modules[k].__file__ for k in ('action_bank','template_world','impulse',
              'policy_data','seq_reinforce','base','response_codec','models.flic','models.tca')]]
    meta = dict(names=train,fit=train[:583],hold=train[583:],options=vars(opts),chunk=a.chunk,
                source={Path(p).name:sha(Path(p).read_bytes()) for p in source},
                frozen=sha(a.manifest.read_bytes()),split_sha256=sha(Path('large/split.json').read_bytes()),
                device=torch.cuda.get_device_name() if DEVICE=='cuda' else DEVICE,torch=str(torch.__version__))
    a.out.mkdir(exist_ok=True)
    info = a.out/'config.json'
    if info.exists():
        assert json.loads(info.read_text())==meta
    else:
        info.write_text(json.dumps(meta,indent=1))
    for sub in ('train','context'):
        (a.out/sub).mkdir(exist_ok=True)
    db,masks,model = train_images(),train_labels(a.masks),Model('L')
    net = model.net
    start = time.monotonic()
    for i,name in enumerate(train):
        filename = Path(name).stem+'.pt'
        file,ctx = (a.out/key/filename for key in ('train','context'))
        if file.exists() and ctx.exists():
            continue
        s,_,h = prepare(model,db,name)
        predicted,err = template_state(net,s,h,None,opts,templates,with_error=True)
        act = {k:predicted[k][0] for k in ('ids','delta','valid','feature')}
        effects,rate = probes(net,s,h,act,err,a.chunk)
        w = regions(s)
        measured = quadratic(err,effects,w)
        torch.testing.assert_close(measured['initial'],predicted['initial'][0],rtol=1e-5,atol=1e-3)
        measured.update(act,rate=rate,area=predicted['area'][0],base_rate=predicted['base_rate'][0])
        measured.update({'est_'+k:predicted[k][0] for k in ('gram','linear','rate','initial')})
        support = pack_support(err,w)
        aux = dict(support._asdict(),ids=act['ids'],delta=act['delta'],
                   header=channel_header_bits(s.q,act['ids'],act['delta']),
                   correction=torch.zeros_like(act['delta']),
                   response=effects.flatten(1)[:,support.pixel])
        # No label participates in proposal, template inference or measured response construction.
        gt = label(masks,name)
        measured.update({'gt_'+k:v for k,v in quadratic(err,effects,gt).items()})
        measured['gt_area'] = gt.sum().view(1)
        write(aux,ctx)
        write(measured,file)
        if i%16==0 or i+1==len(train):
            print(i+1,len(train),name,round(time.monotonic()-start,2),
                  'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    records = {file.relative_to(a.out).as_posix():sha(file.read_bytes())
               for sub in ('train','context') for file in sorted((a.out/sub).glob('*.pt'))}
    assert len(records)==2*len(train)
    (a.out/'hashes.json').write_text(json.dumps(records,indent=1))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('overnight-1227/frozen.json'))
    p.add_argument('--masks',type=Path,default=Path('overnight-1227/masks'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,default=647)
    p.add_argument('--chunk',type=int,default=16)
    p.add_argument('--direct',type=int,default=128)
    p.add_argument('--saving',type=int,default=16)
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run(p.parse_args())
