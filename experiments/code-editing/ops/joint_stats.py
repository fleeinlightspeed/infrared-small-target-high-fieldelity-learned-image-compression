"""Compute search budgets, solver traces, and transfer gains over Z for fixed splits."""
from analyze import *
from extra import read
import argparse

def budget(dest,split,start,n,tags):
    path=root/'tables'/dest
    names=(root/'inputs'/(split+'.txt')).read_text().splitlines()[start:start+n]
    assert len(names)==n
    details=[];results=[];anchors={}
    for tag in tags:
        collected=[]
        for name in names:
            record=run/tag/'packets'/(name[:-4]+'_z+0.json')
            a=json.loads(record.read_text())
            assert a['name']==name and a['config']['split']==split and a['config']['tag']==tag
            assert len(a['trial'])==1
            trial=a['trial'][0];b=a['base'];tr=a['trace']
            assert trial['size']<=b['size'] and trial['all_sse']<=1.01*b['all_sse']
            assert trial['score']<=b['score']+.01
            assert anchors.setdefault(name,b['sha'])==b['sha']
            combo=a['config']['method']=='selection'
            assert tr['tries']<=(24 if combo else 12)
            if combo:
                best=min(tr['options'],key=lambda x:(x['score'],x['size']))
                assert best['tag']==tr['source'] and best['sha']==trial['sha']
                adopted=int(tr['source']==a['config']['options'][1])
                rounds=None;proposals=None
            else:
                adopted=None
                count=a['config'].get('target',16)+a['config'].get('saving',8)+a['config'].get('paired',0)
                rounds=(tr['measured']-1)//(count+1)
                proposals=count*rounds
                assert tr['measured']==1+rounds+proposals and 0<=rounds<=a['config']['steps']
                if 'trajectory'in tr:
                    assert len(tr['trajectory'])==rounds
                    assert all(int(x['searched'])==count for x in tr['trajectory'])
            assert (run/tag/'packets'/trial['stream']).read_bytes()[:4]==b'FLX1'
            collected.append(dict(tag=tag,name=name,base_sha=b['sha'],sha=trial['sha'],size=trial['size'],
                initial=b['size'],score_before=b['score'],score=trial['score'],core=trial['core'],
                core_before=b['core'],reused=int(trial['sha']==b['sha']),rounds=rounds,trials=proposals,
                measurements=tr['measured'],attempts=tr['tries'],edits=tr['edits'],joints=tr.get('joints',0),
                alternative=adopted,seconds=trial['time']))
        def vals(k):return [x[k] for x in collected if x[k]is not None]
        def avg(k):
            items=vals(k)
            return sum(items)/len(items)if items else None
        def total(k):return sum(vals(k))
        results.append(dict(tag=tag,n=n,mean_edits=avg('edits'),mean_joints=avg('joints'),mean_rounds=avg('rounds'),
                      mean_proposals=avg('trials'),mean_measured=avg('measurements'),mean_attempts=avg('attempts'),
                      max_attempts=max(vals('attempts')),reused=total('reused'),chosen_pair=total('alternative'),
                      mean_seconds=avg('seconds'),median_seconds=float(np.median(vals('seconds'))),
                      core_proxy=10*math.log10(total('core_before')/total('core')),
                      score_proxy=10*math.log10(total('score_before')/total('score')),
                      actual_delta=100*(total('size')/total('initial')-1)))
        details.extend(collected)
    output(path/'budgets.csv',results);output(path/'budget_images.csv',details)
    (path/'budgets.json').write_text(json.dumps(results,indent=1,allow_nan=False))
    print(dest,'search budgets and constraints',n,len(tags))

def difference(path,first,last,ref,series,label):
    valid=(root/'inputs/test.txt').read_text().splitlines()[first:last];n=len(valid)
    base=load(ref)['raw']
    idx=np.random.default_rng(20261226).integers(0,n,size=(5000,n))
    result=[]
    for k in series:
        data=load(k)['raw']
        a=[base[nm]for nm in valid];b=[data[nm]for nm in valid]
        def change(metric):
            x=v(a,metric);y=v(b,metric)
            spread=ci(10*np.log10(x[idx].sum(1)/y[idx].sum(1)))
            return 10*np.log10(x.sum()/y.sum()),*spread
        delta,lo,hi=change('target_sse');gain,left,right=change('instance_mse_sum');bg,blo,bhi=change('bg_sse')
        x=v(a,'target_sse');y=v(b,'target_sse')
        result.append(dict(scope=label,n=n,ref=ref,method=k,gain=delta,lo=lo,hi=hi,
            inst=gain,inst_lo=left,inst_hi=right,bg=bg,bg_lo=blo,bg_hi=bhi,
            win=int(np.sum(x>y+1e-6)),loss=int(np.sum(x<y-1e-6)),bpp=8*v(b,'bytes').mean()/65536,
            change_bytes=int(v(b,'bytes').sum()-v(a,'bytes').sum()),
            change_pct=100*(v(b,'bytes').sum()/v(a,'bytes').sum()-1)))
    return result

def main(dest,split,n,tags):
    budget(dest,split,0,n,tags)
    if split=='test':
        path=root/'tables'/dest
        a=tags[0];b=tags[1:]
        out=difference(path,0,n,a,b,'all')
        if n>32:
            out+=difference(path,0,32,a,b,'first32')
            out+=difference(path,32,n,a,b,'remaining')
        output(path/'versus_Z.csv',out)
        (path/'versus_Z.json').write_text(json.dumps(out,allow_nan=False,indent=1))
        for r in out:print(r['scope'],r['method'],'vs',r['ref'],'%+.3f [%+.3f,%+.3f], %+.3f%%'%(r['gain'],r['lo'],r['hi'],r['change_pct']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('split',choices=['train','test']);p.add_argument('n',type=int)
    p.add_argument('tags',nargs='+')
    main(**vars(p.parse_args()))
