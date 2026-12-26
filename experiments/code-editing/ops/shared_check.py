"""Compare duplicated and shared computations for both budgets without a model."""
from analyze import *
from packets import parts
from confirm_values import compare

def check(n=6,save=False):
    rows=[]
    for name in (root/'inputs/train.txt').read_text().splitlines()[:n]:
        for budget in [16,32]:
            method='Pair'+str(budget)
            dirs=[run/(tag+method) for tag in ('Tr','Check')]
            a,b=[json.loads((p/'packets'/(name[:-4]+'_z+0.json')).read_text()) for p in dirs]
            assert a['name']==b['name']==name and a['base']['sha']==b['base']['sha']
            assert a['config']['steps']==b['config']['steps']==budget
            assert a['trace']==b['trace']
            x,y=a['trial'][0],b['trial'][0]
            assert {k:v for k,v in x.items() if k!='time'}=={k:v for k,v in y.items() if k!='time'}
            files=[p/'packets'/x['stream'] for p in dirs]
            for path in files:parts(path,x)
            assert files[0].read_bytes()==files[1].read_bytes()
            buf=[d/(Path(x['stream']).stem+'.npz')for d in dirs]
            with np.load(buf[0],allow_pickle=False)as u,np.load(buf[1],allow_pickle=False)as v2:
                assert set(u.files)==set(v2.files)=={'q','r','dy','idx'}
                for k in u.files:assert np.array_equal(u[k],v2[k])
            rows.append(dict(name=name,budget=budget,steps=len(a['trace']['trajectory']),
                   sha=x['sha'],size=x['size'],edits=a['trace']['edits'],checked=True))
    assert len(rows)==2*n
    folder=root/'checks'
    if save:
        output(folder/'shared_compare.csv',rows)
        (folder/'shared_compare.json').write_text(json.dumps(rows,indent=1))
    else:compare(rows,json.loads((folder/'shared_compare.json').read_text()),[])
    print('shared prefix',len(rows),'identical files, all integer arrays and',sum(r['steps']for r in rows),'rounds')
if __name__=='__main__':check(save=True)
