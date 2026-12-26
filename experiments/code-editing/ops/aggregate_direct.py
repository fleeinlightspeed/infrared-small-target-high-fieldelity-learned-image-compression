"""Combine independently decoded A trials using identical reference records."""
import json,shutil
from pathlib import Path
from analyze import root,aggregate,output
from extra import read
import packets
def data(f):return json.loads(f.read_text())
def join(name,sources):
    dst=root/'tables'/name
    dst.mkdir(parents=True,exist_ok=True)
    tags=[];all_frames={};traces={}
    for source in sources:
        path=root/'tables'/source
        assert path!=dst
        stats=data(path/'stats.json')
        assert stats['rows'][0]['label']=='A'
        if not tags:names=stats['names']
        assert names==stats['names']
        for tag in stats['notes']:
            assert tag not in tags and tag.startswith('A100_')
            tags.append(tag)
            out=dst/'evaluated'/tag
            out.mkdir(parents=True,exist_ok=True)
            for k in ('results.csv','dists.csv','chosen.json','objects.csv'):
                src=path/'evaluated'/tag/k
                if (out/k).exists():assert (out/k).read_bytes()==src.read_bytes()
                else:shutil.copyfile(src,out/k)
        for r in read(path/'trajectory.csv'):
            key=r['name'],r['tag'],int(r['step'])
            assert key not in traces
            traces[key]=r
        tiles=data(path/'patches.json')
        assert list(tiles)==names
        for key,pic in tiles.items():
            group=all_frames.setdefault(key,dict(cuts=pic['cuts'],options={}))
            assert group['cuts']==pic['cuts']
            for method,x in pic['options'].items():
                assert group['options'].setdefault(method,x)==x
    checks=[traces[n,t,k]for n in names for t in tags for k in (1,5,10,25,50,75,100)]
    assert len(checks)==len(traces)
    output(dst/'trajectory.csv',checks)
    (dst/'patches.json').write_text(json.dumps(all_frames,allow_nan=False))
    aggregate(dst,tags)
    packets.run_audit(name,tags)
    print('combined',tags,len(checks),'independently decoded candidates')
if __name__=='__main__':
    import sys
    join(sys.argv[1],sys.argv[2:])
