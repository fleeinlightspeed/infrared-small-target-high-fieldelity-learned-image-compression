"""Paired four-cell comparison of iteration budget and joint proposal construction."""
from analyze import *
from extra import read
import argparse
def study(table):
    folder=root/'tables'/table
    names=json.loads((folder/'stats.json').read_text())['names']
    n=len(names)
    tags=['Zlocal','TPair16','TLongZ','TPair32']
    data={}
    for tag in tags:
        obs={q['name']:q for q in read(folder/'evaluated'/tag/'results.csv')if q['kind']=='raw'}
        assert set(obs)==set(names)
        data[tag]=[obs[name]for name in names]
    checks=[]
    # Audit all common search trajectories, not just the delivered packets.
    for name in names:
        def record(tag):
            return json.loads((run/tag/'packets'/(name[:-4]+'_z+0.json')).read_text())
        a=record('TPair16');b=record('TPair32')
        assert a['base']['sha']==b['base']['sha']
        s=a['trace']['trajectory'];t=b['trace']['trajectory']
        assert len(s)==min(len(t),16)and s==t[:len(s)]
        if len(s)<16:assert a['trial'][0]['sha']==b['trial'][0]['sha']
        for tag,trace,ref in [('TPair16',s,a),('TPair32',t,b)]:
            for r in trace:
                d,e=r['proxy_errors']
                assert 0<=d<1.e12 and 0<=e<1.e12 and r['searched']==24
                checks.append(dict(name=name,tag=tag,step=r['round'],pair_step=r['joint'],
                    proceeded=int(r['pick']>=0),score_error=d,rate_error_bits=e,
                    chosen_path=int(r['round']<=ref['trace']['step'])))
    output(folder/'proxy_check.csv',checks)
    results=[]
    for title,i,j in [('all',0,n)]+([('first32',0,32),('remaining',32,n)]if n>32 else []):
        length=j-i
        idx=np.random.default_rng(20261226).integers(length,size=(5000,length))
        for metric in ('target_sse','instance_mse_sum','bg_sse','bytes'):
            terms=[]
            totals=[]
            for tag in tags:
                values=v(data[tag][i:j],metric)
                factor=1 if metric=='bytes'else -10
                vals=values[idx].sum(1)
                vals0=values.sum()
                f=np.log if metric=='bytes'else np.log10
                terms.append(f(vals)*factor);totals.append(f(vals0)*factor)
            for label,co in [('pair_16',[-1,1,0,0]),('pair_32',[0,0,-1,1]),
                    ('more_z',[-1,0,1,0]),('more_pair',[0,-1,0,1]),('interaction',[1,-1,-1,1])]:
                delta=np.dot(co,totals);samples=np.dot(co,terms)
                if metric=='bytes':
                    delta=100*np.expm1(delta);samples=100*np.expm1(samples)
                left,right=ci(samples)
                results.append(dict(scope=title,n=length,metric=metric,comparison=label,change=float(delta),lo=left,hi=right))
    output(folder/'factorial.csv',results)
    (folder/'factorial.json').write_text(json.dumps(results,indent=1,allow_nan=False))
    print('Verified',n,'trajectory prefixes;',len(checks),'actual proposal batches')
    for r in results:
        if r['metric']=='target_sse':print(r['scope'],r['comparison'],'%+.4f [%+.4f, %+.4f]'%(r['change'],r['lo'],r['hi']))
if __name__=='__main__':
    for tag in sys.argv[1:]:study(tag)
