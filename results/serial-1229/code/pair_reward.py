"""Document that the legacy reward experiment changes only linear_mix."""
from report import ROOT,read
import sys,json
def paired(x,y):
    first,second=[read(ROOT/'runs'/k/'fit/config.json') for k in (x,y)]
    assert all(first[k]==second[k] for k in ('hold','fit','split','files','initial','teacher','source','parameters','trainable','projection_actions','calibration','gpu','torch'))
    keys={k:(v,second['args'][k]) for k,v in first['args'].items() if v!=second['args'][k]}
    assert set(keys)=={'out','linear_mix'}
    assert {k for k,v in first['reward'].items() if v!=second['reward'][k]}=={'linear_mix'}
    print('matched inputs',first['initial'][:8],len(first['files']),'files, all shared except',keys)
    (ROOT/('reward_pair_'+x+'_'+y+'.json')).write_text(json.dumps(dict(differences=keys,
        initial=first['initial'],seed=first['args']['seed'],split=first['split'],files=len(first['files']),
        batches=37*14,updates=37*14*2),indent=2))
if __name__=='__main__':paired(*sys.argv[1:])

