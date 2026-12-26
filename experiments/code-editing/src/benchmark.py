"""Repeat fixed test cases without competing experiment processes, rotating method order."""
from paired import *
from score import rows_csv
from joint import execute
import paired_budget
import statistics

def measure(n,post,prefix):
    assert DEVICE=='cuda' and torch.are_deterministic_algorithms_enabled()
    assert os.environ.get('CE_GRAPH')=='1'
    names=(HERE/'inputs/test.txt').read_text().splitlines()[:n+1]
    assert len(names)==n+1
    m=Model('L');db=Images();cd=Coder(m);fe=Features().to(DEVICE)
    methods=['L100_gao','L100_naive','L100_li02','L100_li','Zlocal']+post
    results=[];runroot=HERE/'runs'
    for j,name in enumerate(names):
        f=name[:-4]+'_z+0.json'
        rotated=methods[j%len(methods):]+methods[:j%len(methods)]
        for k,tag in enumerate(rotated):
            assert prefix.isalnum()
            timing=prefix+'_'+tag
            src=runroot/tag;dest=runroot/timing
            ref=json.loads((src/'packets'/f).read_text())
            cfg=Namespace(**ref['config']);cfg.tag=timing
            assert not (dest/f).exists() and not (dest/'packets'/f).exists()
            torch.cuda.reset_peak_memory_stats()
            begin=now()
            if tag=='Zlocal':run_z(m,db,cd,name,timing)
            elif tag.startswith('L100_'):
                run(m,db,[name],cfg,0,fe)
                pack_one(m,cd,db,dest/f,[],True)
            elif tag in ('TPair16','TLongZ','TPair32','TControl18'):
                execute(m,db,cd,name,cfg.method,timing,'test')
            else:raise ValueError(tag)
            elapsed=now()-begin
            trial=json.loads((dest/'packets'/f).read_text())
            assert trial['base']['sha']==ref['base']['sha']
            expected=[p['sha']for p in ref['trial']]
            same=expected==[p['sha']for p in trial['trial']]
            results.append(dict(name=name,warmup=int(j==0),tag=tag,position=k,wall=elapsed,
                search=trial['trial'][-1]['time'],candidates=len(expected),all_match=int(same),
                peak_mib=torch.cuda.max_memory_allocated()/2**20))
            print('benchmark',name,tag,round(elapsed,3),'seconds',same,flush=True)
    rows_csv(HERE/'checks'/'timing_frames.csv',results)
    summary=[]
    for tag in methods:
        group=[a for a in results if not a['warmup'] and a['tag']==tag]
        assert len(group)==n
        raw=[a['wall']for a in group]
        search=[a['search']for a in group]
        summary.append(dict(tag=tag,n=n,wall_mean=statistics.mean(raw),wall_median=statistics.median(raw),
            wall_min=min(raw),wall_max=max(raw),search_mean=statistics.mean(search),search_median=statistics.median(search),
            exact=sum(a['all_match']for a in group)))
        print('timing',tag,'wall %.3f median %.3f search %.3f'%(statistics.mean(raw),statistics.median(raw),statistics.mean(search)),flush=True)
    rows_csv(HERE/'checks'/'timing_summary.csv',summary)
    assert all(r['all_match']for r in results),'compare logged bitstreams before reporting timing'
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=8)
    p.add_argument('--post',nargs='*',default=[])
    p.add_argument('--prefix',default='Timed')
    measure(**vars(p.parse_args()))
