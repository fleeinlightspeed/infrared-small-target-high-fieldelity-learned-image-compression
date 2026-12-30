"""Audit fixed choices and group across seeds, allowing no cross-seed selection."""
from report import ROOT,read,save_csv
from check_orders import load
from seeds import measure
def main():
    base=ROOT/'runs'
    rows=[]
    bc=['T01','T05','T06']
    direct=['U08','U18','U19']
    for ids,stem in [(bc,'teacher'),(direct,'direct')]:
        ref=None
        for k,seed in zip(ids,[1729,2718,3141]):
            cfg=read(base/k/'fit/config.json')
            m=read(base/k/'hold/verified.json')['metrics']
            args=cfg['args'].copy()
            assert args.pop('seed')==seed and len(cfg['fit'])==583
            args.pop('out',None)
            if ref is None: ref=args
            else: assert ref==args
            if stem=='direct':
                config,log,batches=load(k)
                assert log[-1]['updates']==1036
                assert config['teacher'] is None
                endpoint='final.pt'
            else:
                assert args['warm']==18 and args['epochs']==0
                endpoint='bc_018.pt'
            files=read(base/k/'manifest.json')
            assert files[-1]['weights'].endswith('/'+k+'/fit/'+endpoint)
            rows.append(dict(seed=seed,type=stem,arm=k,checkpoint=endpoint,gain=m['gain'],
                             milliseconds=m['ms'],worse=m['worse'],oversize=m['oversize'],bg=m['bg']))
    save_csv(ROOT/'one_stage_seeds.csv',rows)
    for u,v in [(bc,['E00']*3),(direct,['E00']*3),(direct,bc),(direct,['E04']*3)]:
        measure(u,v)
if __name__=='__main__':main()

