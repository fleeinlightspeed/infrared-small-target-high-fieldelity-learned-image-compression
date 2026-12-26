"""Training split pilot using only the original pixels and predicted map."""
import argparse
from analyze import *
from packets import parts
def evaluate(dest,n,tags):
    names=(root/'inputs/train.txt').read_text().splitlines()[:n]
    checksums={};rows=[];summary=[]
    folder=root/'tables'/dest;folder.mkdir(parents=True,exist_ok=True)
    for t in tags:
        scores=[]
        for k in names:
            s=k[:-4]
            pk=run/t/'packets'
            meta=json.loads((pk/(s+'_z+0.json')).read_text())
            cfg=meta['config']
            assert cfg['tag']==t and cfg['split']=='train' and meta['name']==k
            b=meta['base']
            assert checksums.setdefault(k,b['sha'])==b['sha']
            parts(pk/(s+'_base.bin'),dict(b,dy=1.,zidx=0))
            for r in meta['trial']:parts(pk/r['stream'],r)
            last=meta['trial'][-1]
            viable=[r for r in meta['trial']if r['size']<=b['size'] and r['all_sse']<=1.01*b['all_sse']]
            chosen=min([b]+viable,key=lambda r:(r['score'],r['size']))
            scores.append(dict(tag=t,name=k,step=chosen.get('step',0),raw_time=last['time'],bytes=b['size'],
                raw=last['size'],cap=chosen['size'],initial=b['score'],final=last['score'],chosen=chosen['score'],
                core_before=b['core'],core_chosen=chosen['core'],raw_full=last['all_sse']/b['all_sse'],
                cap_full=chosen['all_sse']/b['all_sse'],accepted=int(chosen['sha']!=b['sha'])))
        def total(k):return sum(a[k]for a in scores)
        def db(a,b):return 10*math.log10(total(a)/total(b))
        result=dict(tag=t,images=n,used=total('accepted'),raw_gain_proxy=db('initial','final'),gain_proxy=db('initial','chosen'),
           core_gain_proxy=db('core_before','core_chosen'),raw_rate=100*(total('raw')/total('bytes')-1),
           rate=100*(total('cap')/total('bytes')-1),mean_time=total('raw_time')/n)
        print(t,n,'used',result['used'],'predicted region dB %.3f raw %.3f core %.3f bytes %+.2f%%'%(
              result['gain_proxy'],result['raw_gain_proxy'],result['core_gain_proxy'],result['rate']))
        rows.extend(scores);summary.append(result)
    output(folder/'by_image.csv',rows);output(folder/'screen.csv',summary)
    (folder/'screen.json').write_text(json.dumps(summary,indent=1,allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('n',type=int);p.add_argument('tags',nargs='+')
    evaluate(**vars(p.parse_args()))
