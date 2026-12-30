"""Replay one DAgger-mixture branch, with no writes to historical experiment directories."""
from pathlib import Path
import os,sys,shutil,json,time
import torch
import shared28 as ref
import actor28
import paired28
import protocol28 as proto
from dev28 import train_stop

def run(tag,stop_epochs,at):
    assert tag in {a+str(r).zfill(2) for a in 'CNMW' for r in [1,2]}
    root=Path(os.environ['O'])
    old=Path(os.environ['OLD_RANDOM']).resolve()
    d=old/tag
    i=int(tag[-1]);arm=tag[0]
    sub=ref.WORK/tag
    epoch=30 if at=='last' else int(at)
    assert epoch in range(1,31)
    ref.fix_precision()
    t0=time.monotonic()
    report=dict(tag=tag,mode=at,action_epoch=epoch,stop_epochs=stop_epochs)
    if at=='last':
        # New work folders only. Original visits and upstream collectors are read-only.
        ref.WORK.mkdir(parents=True,exist_ok=False)
        sub.mkdir()
        name='M' if arm=='W' else arm
        if i>1:
            (ref.WORK/(name+'01')).symlink_to(old/(name+'01'),target_is_directory=True)
        if arm=='W':
            (ref.WORK/('M%02d'%i)).symlink_to(old/('M%02d'%i),target_is_directory=True)
        else:
            (sub/'visits').symlink_to(d/'visits',target_is_directory=True)
        if (d/'labels.pt').exists():shutil.copyfile(d/'labels.pt',sub/'labels.pt')
        if arm=='W':paired28.run('action',i)
        else:actor28.run(arm,i)
        cfg=ref.read(sub/'action/config.json')
        prior=ref.read(d/'action/config.json')
        assert all(cfg[z]==prior[z] for z in ['names','epochs','demos','student_per_epoch','seed',
              'parameters','init_trainable_sha','visits','visit_sizes','temperature','mass','share','batch','lr'])
        assert cfg['total_per_epoch']==13555
        report.update(training_s=time.monotonic()-t0,visit_sizes=cfg['visit_sizes'],epochs=[])
        for j in range(31):
            rel='action/epoch_%03d.pt'%j
            x=ref.load(sub/rel);y=ref.load(d/rel)
            assert x['visit_indices']==y['visit_indices']
            assert x['stats']['steps']==y['stats']['steps']
            identical=all(torch.equal(v,y['weights'][k]) for k,v in x['weights'].items())
            report['epochs'].append(dict(epoch=j,match=identical,steps=x['stats']['steps'],
                fingerprint=x['stats']['hash'],old_hash=y['stats']['hash']))
        shutil.copyfile(sub/'action/config.json',root/'action_config.json')
        model=sub/('action/epoch_%03d.pt'%epoch)
    else:
        model=d/('action/epoch_%03d.pt'%epoch)
    cached=d/('endpoints/epoch_%03d.pt'%epoch)
    source=d/('action/epoch_%03d.pt'%epoch)
    verified=ref.read(d/('epochs/epoch_%03d.json'%epoch))
    assert ref.digest(source)==verified['action_sha'] and ref.digest(cached)==verified['endpoints_sha']
    actor=ref.from_checkpoint(model,'cuda')
    saved=ref.load(source)['weights']
    same=all(torch.equal(v.cpu(),saved[k]) for k,v in actor.state_dict().items())
    report.update(actor_exact=same,endpoint_hash=ref.digest(cached))
    if same:
        records=ref.load(cached)
    else:
        from prefix28 import CachedEndpoints
        from dev28 import Model
        records=CachedEndpoints(Model('L'),ref.split80()[0]).collect(actor)
    policy,hist=train_stop(actor,records,epochs=stop_epochs)
    assert len(hist['heads'])==stop_epochs+1
    if stop_epochs==60:
        original=ref.load(d/('policy/epoch_%03d.pt'%epoch))['weights']
        report['policy_exact']=all(torch.equal(v.cpu(),original[k]) for k,v in policy.state_dict().items())
    report.update(stop_seed=hist['seed'],stop_loss=hist['loss'][-1],total_s=time.monotonic()-t0)
    ref.save(root/'chosen.pt',dict(arch=proto.POLICY,epoch=epoch,weights=policy.state_dict(),stop_epoch=stop_epochs))
    ref.write(root/'comparison.json',report)
    print('action exact',same,'final exact',report.get('policy_exact'),
          'matched',sum(v['match'] for v in report.get('epochs',[])),'seconds',round(report['total_s'],2))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3])

