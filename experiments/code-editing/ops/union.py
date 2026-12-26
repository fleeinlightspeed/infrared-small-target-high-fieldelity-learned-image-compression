"""Choose between two byte-feasible, compatible FLX1 streams using encoder data only."""
import argparse,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1];run=root/'runs'

def save(path,contents):
    if path.exists():assert path.read_bytes()==contents,path
    else:
        tmp=path.with_suffix('.part')
        tmp.write_bytes(contents)
        tmp.replace(path)
def combine(split,n,start,z,proposal,dest):
    assert z!=dest and proposal!=dest
    out=run/dest/'packets';out.mkdir(parents=True,exist_ok=True)
    names=(root/'inputs'/(split+'.txt')).read_text().splitlines()[start:start+n]
    assert len(names)==n
    wins=0
    for name in names:
        s=name[:-4];record=s+'_z+0.json'
        candidates=[]
        for source in (z,proposal):
            p=run/source/'packets'
            meta=json.loads((p/record).read_text())
            assert meta['name']==name and meta['config']['arch']=='L' and meta['config']['split']==split
            assert len(meta['trial'])==1
            raw=meta['trial'][0];origin=meta['base']
            for filename,rec in [(s+'_base.bin',origin),(raw['stream'],raw)]:
                b=(p/filename).read_bytes()
                assert b[:4]==b'FLX1' and len(b)==rec['size'] and hashlib.sha256(b).hexdigest()==rec['sha']
            assert raw['size']<=origin['size'] and raw['all_sse']<=1.01*origin['all_sse']
            candidates.append((source,origin,raw,b,meta['trace']))
        assert candidates[0][1]['sha']==candidates[1][1]['sha']
        source,origin,raw,b,st=min(candidates,key=lambda x:(x[2]['score'],x[2]['size']))
        wins+=int(source==proposal)
        stem=s+'_mix.bin'
        trace=dict(source=source,options=[dict(tag=t,sha=v['sha'],score=v['score'],size=v['size'])for t,_,v,_,_ in candidates],
                   measured=sum(x[-1]['measured']for x in candidates),tries=sum(x[-1]['tries']for x in candidates),
                   edits=st['edits'])
        trial=dict(raw,stream=stem,time=sum(x[2]['time']for x in candidates))
        cfg=dict(tag=dest,method='selection',arch='L',split=split,steps=16,options=[z,proposal],fixed=True)
        meta=dict(name=name,config=cfg,base=origin,trial=[trial],trace=trace)
        save(out/record,json.dumps(meta,indent=1,allow_nan=False).encode())
        save(out/stem,b)
        save(out/(s+'_base.bin'),(run/z/'packets'/(s+'_base.bin')).read_bytes())
        if source==proposal:
            # Keep the actual chosen latent values for the descriptive localization study.
            q=(run/proposal/(Path(raw['stream']).stem+'.npz')).read_bytes()
            save(out.parent/(Path(stem).stem+'.npz'),q)
    print('selection',n,'images',split,proposal,'preferred',wins,'Z preferred',n-wins)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('z');p.add_argument('proposal');p.add_argument('dest')
    p.add_argument('--split',choices=['test','train'],required=True)
    p.add_argument('--n',type=int,required=True);p.add_argument('--start',type=int,default=0)
    combine(**vars(p.parse_args()))
