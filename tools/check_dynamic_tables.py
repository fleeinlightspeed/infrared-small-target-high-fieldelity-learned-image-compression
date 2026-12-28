"""Fast, standard-library checks from Git tables alone.

This command checks arithmetic, alignment, limits, and recorded hashes. Use the
separate research and packet supplements for file contents and bootstrap replay.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
RESULTS=REPO/'results'
TABLE=RESULTS/'dynamic-1227'
MAIN=('test','q075','q0875','q1125','q125','q150','IRSTD-1K','SIRST')
LOCK={'frozen':'9017ce1701f697848e839eabafd80ab663db12605da2460cda5f90abe5848837',
      'compact':'7b1277a7ce7cd46964041b73a4a474973d84ee778e4f230db5c53ddb3ede7ade',
      'sources':'d52c33d2ff5f6b3c646f4443e7009bfaa89e1f82f14a65ca07765b7b63676487',
      'rotation':'3fb046e7b1329d3121c418a3233854869016ec12e221ef2e951b1f42c1d37e34'}


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def grouped(path):
    result=defaultdict(list)
    for r in rows(path):
        result[r['method']].append(r)
    return result


def db(x,y):
    return 10*math.log10(x/y)


def near(a,b):
    assert math.isclose(float(a),float(b),rel_tol=2.e-10,abs_tol=2.e-9),(a,b)


def check(folder,verbose=False):
    meta=load(folder/'audit.json')
    n,side=meta['images'],meta['side']
    names=[name for part in meta['splits'].values() for name in part['names']]
    assert n==len(set(names))==len(names) and side in (256,512)
    if folder.name in MAIN:
        kind='frozen' if folder.name=='test' else 'compact'
        assert meta['config']==load(TABLE/(kind+'.json')) and meta['sha256']==LOCK[kind]
        assert meta['source']==load(TABLE/'sources.json')
        if side==256:
            assert names==(REPO/'experiments/code-editing/inputs/test.txt').read_text().splitlines()
            assert n==664
        else:
            assert (folder.name,n) in [('IRSTD-1K',201),('SIRST',34)]
    data=grouped(folder/'details.csv')
    objects=grouped(folder/'instances.csv')
    specs={v['name']:v['config'] for v in meta['config']}
    assert set(data)=={'L',*specs}|({'A'} if folder.name=='test' else set())
    assert meta['frames']==(len(specs)+1)*n
    scores={r['method']:r for r in rows(folder/'summary.csv') if int(r['images'])==n}
    gaps={(r['reference'],r['method']):r for r in rows(folder/'contrasts.csv') if int(r['images'])==n}
    assert data.keys()==scores.keys()
    def positions(k):
        return [(v['name'],v['id'],v['area'],v['missed']) for v in objects[k]]
    identity=positions('L')
    assert sum(int(u[2]) for u in identity)==sum(int(v['target']) for v in data['L'])
    totals={}
    for k,group in data.items():
        assert [v['name'] for v in group]==names
        assert positions(k)==identity
        for r,l in zip(group,data['L']):
            assert r['target']==l['target'] and len(r['sha'])==64 and len(r['luma_sha'])==64
            if k in specs:
                budget=specs[k].get('steps',16)
                assert 0<=int(r['edits'])<=int(r['attempted'])<=int(r['planned'])<=budget<=32
                assert int(r['size'])<=int(l['size']) and int(r['probes'])==0
                if r['reason']=='accepted':
                    assert int(r['size'])==int(r['trial_bytes']) and int(r['edits'])>0
                    assert float(r['guard_delta'])<0 and r['sha']!=l['sha']
                else:
                    assert r['reason'] in ('bytes','quality','stop') and int(r['edits'])==0
                    assert all(r[v]==l[v] for v in ('sha','luma_sha','sse','bg','size'))
                    assert (int(r['trial_bytes'])>int(l['size']))==(r['reason']=='bytes')
        area=sum(int(v['target']) for v in group)
        z=sum(int(v['size']) for v in group)
        x,y=[math.fsum(float(v[key]) for v in group) for key in ('sse','bg')]
        inst=math.fsum(float(o['sse'])/int(o['area']) for o in objects[k])
        near(x,math.fsum(float(o['sse']) for o in objects[k]))
        values=dict(images=n,target_px=area,bytes=z,bpp=8*z/(n*side**2),target=db(255**2*area,x),
                    bg=db(255**2*(n*side**2-area),y),full=db(255**2*n*side**2,x+y),
                    instance_n=len(identity),instance=db(255**2*len(identity),inst))
        if k in specs:
            values.update(edits=sum(int(v['edits']) for v in group)/n,
                          actor_calls=sum(int(v['actor_calls']) for v in group)/n,
                          fallback_bytes=sum(v['reason']=='bytes' for v in group),
                          fallback_quality=sum(v['reason']=='quality' for v in group))
        for field,value in values.items():
            near(scores[k][field],value)
        totals[k]=values
    for (ref,k),r in gaps.items():
        a,b=totals[ref],totals[k]
        for col,field in [('gain','target'),('bg_gain','bg'),('full_gain','full'),('instance_gain','instance')]:
            near(r[col],b[field]-a[field])
        near(r['extra_bytes'],b['bytes']-a['bytes'])
        byte_steps=[int(new['size'])-int(old['size']) for old,new in zip(data[ref],data[k])]
        near(r['over'],sum(delta>0 for delta in byte_steps))
        near(r['shorter'],sum(delta<0 for delta in byte_steps))
        if ref=='L':
            for field,op in [('better',lambda x,y:x<y),('worse',lambda x,y:x>y),('same',lambda x,y:x==y)]:
                near(r[field],sum(op(float(x['sse']),float(y['sse'])) and int(x['target'])>0
                                  for x,y in zip(data[k],data[ref])))
            if k!='A':
                assert int(r['over'])==0
    if verbose or folder.name in MAIN:
        print(folder.name,n,'images',meta['frames'],'frames')
        for key in ('S24','R2','R4'):
            if key in totals:
                v=gaps['L',key]
                print(f"  {key:4} {float(v['gain']):+.3f} dB   {int(v['extra_bytes']):+} bytes   "
                      f"longer {v['over']}   background {float(v['bg_gain']):+.4f} dB")
    return meta['frames']


def run(args):
    for name,digest in LOCK.items():
        assert hashlib.sha256((TABLE/(name+'.json')).read_bytes()).hexdigest()==digest
    assert load(TABLE/'frozen.json')[:3]==load(TABLE/'compact.json')
    if args.dev:
        folders=sorted(p.parent for p in TABLE.glob('*/audit.json') if p.parent.name not in MAIN)
    else:
        folders=[TABLE/k for k in MAIN]
        if args.all:
            folders.extend(sorted(p.parent for p in TABLE.glob('*/audit.json') if p.parent.name not in MAIN))
    total=sum(check(f,args.verbose) for f in folders)
    print('Validated',len(folders),'table sets covering',total,'packet records')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    p=parser.add_mutually_exclusive_group()
    p.add_argument('--all',action='store_true',help='Check test and development tables')
    p.add_argument('--dev',action='store_true',help='Check only development tables')
    parser.add_argument('--verbose',action='store_true')
    run(parser.parse_args())
