"""Check the shared full training data, starting point, sampling checks and fixed deadlines."""
import json,sys,hashlib,math
from report import save_csv,read,ROOT
def compare(ids):
    anchor=None
    out=[]
    for k in ids:
        fit=ROOT/'runs'/k/'fit'
        cfg=read(fit/'config.json');args=cfg['args']
        log=[json.loads(r) for r in (fit/'learning.jsonl').read_text().splitlines()]
        assert len(cfg['fit'])==583 and len(cfg['hold'])==64
        assert cfg['fit']==read(ROOT/'runs/T01/fit/config.json')['fit']
        assert log[0]['step']==0 and log[-1]['step']==args['steps']==6400
        assert args['batch']==12 and args['views']==10 and args['seed']==1729
        assert all(math.isfinite(r['score']) for r in log)
        if anchor is None:
            anchor,ref=cfg,log
        common=['fit','hold','templates','data_sha','dev_sha','lr','eta_min','sample_seed','source']
        assert all(cfg[z]==anchor[z] for z in common)
        assert [(r['step'],r['sample_check']) for r in log]==[(r['step'],r['sample_check']) for r in ref]
        if not args['scratch']:
            assert cfg['initial']==anchor['initial']
        sha=hashlib.sha256((fit/'final.pt').read_bytes()).hexdigest()
        assert sha==read(fit.parent/'suite.json')[0]['sha256']
        end=read(fit.parent/'hold/verified.json')['metrics']
        out.append(dict(arm=k,kind=args['model'],pretrained=not args['scratch'],aux=args['aux'],
                        unfreeze=args['unfreeze'],weights=cfg['weights'],trainable=cfg['trainable'],
                        initial_ratio=log[0]['core'][0],final_ratio=log[-1]['core'][0],
                        core_cos=log[-1]['core'][1],box_ratio=log[-1]['box'][0],
                        best_step=min(log,key=lambda d:d['score'])['step'],
                        training_s=log[-1]['seconds'],total_s=log[-1]['elapsed'],gain=end['gain'],
                        ms=end['ms'],sha=sha,sample_check=log[-1]['sample_check'],data=cfg['data_sha']))
    save_csv(ROOT/'proxy_checks.csv',out)
    for m in out:
        print('{arm} {kind} {trainable} trainable, mse ratio {initial_ratio:.3f}->{final_ratio:.3f} cosine {core_cos:.4f}, gain {gain:.4f}, {total_s:.1f}s'.format(**m))
    print('verified shared training observations and sampled patches',anchor['data_sha'][:10],ref[-1]['sample_check'][:10])
if __name__=='__main__': compare(sys.argv[1:])

