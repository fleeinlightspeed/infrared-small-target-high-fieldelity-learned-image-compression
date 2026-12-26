"""Independent timing recheck against evaluation paths and actual streams."""
from residual_stats import *
from extra import read
ORDER=ORDER+['Sharp','Feed','Unit','Block','BudgetBlock','Fold','BudgetFold']
def timed(tag='fast',verify=False):
    out=root/'checks'
    data=read(out/(tag+'.csv'))
    cfg=loadj(out/(tag+'.json'))
    assert cfg['routes']==ORDER
    assert cfg['environment']['deterministic']
    names=(root/'inputs/test.txt').read_text().splitlines()
    n=cfg['n'];r=cfg['repeat'];cases=names[:n]
    assert cfg['warmup']==names[n] and len(data)==len(ORDER)*r*n
    assert cfg['allow_busy'] or all(len(x)==1 for x in cfg['load'])
    assert len(cfg['load'])==n*r+1
    groups_={k:[]for k in ORDER}
    for j,row in enumerate(data):
        k,pos=divmod(j,len(ORDER))
        name=row['image'];lab=row['route'];stem=name[:-4]
        assert row['image']==cases[k%n] and int(row['order'])==pos
        assert int(row['repeat'])==k//n+1 and lab==ORDER[(pos+k+1)%len(ORDER)]
        groups_[lab].append(row)
        if lab in ['Sharp','Feed','Unit']:
            buf=raw(run/('Aone_'+lab)/'packets'/(stem+'_z+0_s1.bin'))
            assert sha(buf)==row['sha']and int(row['bytes'])==len(buf)
        else:
            part='matched'if lab in ('Slim','Aligned','AlignedNet','BudgetBlock','BudgetFold') else 'ordinary'
            phase=root/'tables/residual664'
            if lab.endswith(('Fold','Block')):
                kind='fold_' if lab.endswith('Fold') else 'block_'
                d=loadj(phase/(kind+part)/(stem+'.json'))['output']
            else:
                d=loadj(phase/part/(stem+'.json'))['outputs'][lab]
            assert row['verified']=='1' and row['sha']==d['sha']and row['pixels']==d['pixels'] and int(row['bytes'])==d['bytes']
        assert math.isclose(float(row['encode'])+float(row['decode']),float(row['total']))
        assert math.isclose(float(row['prepare'])+float(row['pack']),float(row['encode']))
    stats=[]
    for k,rows in groups_.items():
        result=dict(route=k,n=n,repeat=r)
        for col in ('prepare','encode','pack','decode','total'):
            ms=v(rows,col)
            assert np.all(ms>0)and np.isfinite(ms).all()
            result[col+'_avg']=float(ms.mean())
            result[col+'_median']=float(np.median(ms))
            result[col+'_p95']=float(np.percentile(ms,95))
        result['fps']=1000/result['total_avg']
        result['relative']=result['total_avg']/(stats[0]['total_avg']if stats else result['total_avg'])
        result['peak_mb']=float(v(rows,'gpu_peak_mib').max())
        stats.append(result)
    path=out/(tag+'_summary.json')
    if verify:compare(stats,loadj(path),[])
    else:
        path.write_text(json.dumps(stats,indent=2,allow_nan=False))
        output(out/(tag+'_summary.csv'),stats)
    print('checked',len(data),'runs including fresh predictions, without precomputed files')
    for row in stats:
        print(row['route'],'mean encode/decode',round(row['encode_avg'],3),round(row['decode_avg'],3),'ratio',round(row['relative'],3))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='fast')
    p.add_argument('--verify',action='store_true');timed(**vars(p.parse_args()))
