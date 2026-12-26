"""Recompute the throughput table from emitted bitstreams and wall times."""
from analyze import *
from extra import read
from packets import parts
from confirm_values import compare
import statistics as stats
def verify(prefix='Timed'):
    rows=read(root/'checks/timing_frames.csv')
    table=read(root/'checks/timing_summary.csv')
    scope=[a['tag'] for a in table]
    names=(root/'inputs/test.txt').read_text().splitlines()[:1+int(table[0]['n'])]
    assert len(rows)==len(names)*len(scope)
    total=0
    for j,n in enumerate(names):
        block=rows[j*len(scope):(j+1)*len(scope)]
        offset=j%len(scope)
        assert [r['tag']for r in block]==scope[offset:]+scope[:offset]
        for k,r in enumerate(block):
            assert int(r['position'])==k and int(r['warmup'])==int(j==0) and n==r['name']
            assert 0<float(r['search'])<=float(r['wall']) and int(r['all_match'])==1
            tag=r['tag']
            paths=[run/a/'packets' for a in (tag,prefix+'_'+tag)]
            x,y=[json.loads((d/(n[:-4]+'_z+0.json')).read_text())for d in paths]
            assert x['base']['sha']==y['base']['sha']
            assert len(x['trial'])==len(y['trial'])==int(r['candidates'])
            for u,w in zip(x['trial'],y['trial']):
                assert u['sha']==w['sha'] and u['size']==w['size']
                parts(paths[1]/w['stream'],w)
                total+=1
    for line in table:
        g=[r for r in rows if r['tag']==line['tag'] and int(r['warmup'])==0]
        assert len(g)==int(line['n'])==int(line['exact'])
        for which,fns in [('wall',{'mean':stats.mean,'median':stats.median,'min':min,'max':max}),
                          ('search',{'mean':stats.mean,'median':stats.median})]:
            a=[float(r[which])for r in g]
            for k,f in fns.items():compare(f(a),float(line[which+'_'+k]),[])
    print('timing',len(names)-1,'frames after warmup,',len(table),'methods,',total,'verified packets')
if __name__=='__main__': verify(*sys.argv[1:])
