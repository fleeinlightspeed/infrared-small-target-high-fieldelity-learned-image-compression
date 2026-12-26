"""Use the unchanged two-coordinate solver with a longer budget. Audit its common prefix."""
import argparse
from pathlib import Path
import json
import joint
joint.SETTINGS['Pair32']=(32,12,6,6)
def run(prefix,split,start,n,methods):
    names=(joint.HERE/'inputs'/(split+'.txt')).read_text().splitlines()[start:start+n]
    assert all(k in ['Control18','Pair16','LongZ','Pair32']for k in methods.split(','))
    joint.study(start,n,split,prefix,methods)
    if 'Pair32'not in methods.split(','):return
    rounds=0
    for key in names:
        def get(method):
            f=joint.HERE/'runs'/(prefix+method)/'packets'/(key[:-4]+'_z+0.json')
            return json.loads(f.read_text())
        short=get('Pair16');long=get('Pair32')
        assert short['base']['sha']==long['base']['sha']
        a,b=[r['trace']['trajectory']for r in (short,long)]
        assert a==b[:len(a)],key
        if len(a)<16:
            assert len(a)==len(b)
            assert short['trial'][0]['sha']==long['trial'][0]['sha']
        rounds+=len(a)
    print('checked trajectory prefixes',n,'images',rounds,'rounds')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prefix',required=True)
    p.add_argument('--split',choices=['train','test'],required=True)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--methods',default='Pair32')
    run(**vars(p.parse_args()))
