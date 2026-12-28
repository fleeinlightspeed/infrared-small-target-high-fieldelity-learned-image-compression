"""Split every transmitted file into wire header, coding plan, z and main stream.

Compare the discarded trial lengths with the files actually selected per image.
Only accepted or over-limit trials have been entropy-coded. No extrapolation is
made for candidates rejected on the quality check.
"""
import argparse
from pathlib import Path
import struct

from dynamic_controls import read
from dynamic_results import parse_hyper
from verify_overnight import RESULTS, load, sha, write_table

FIELDS = ('framing','plan','hyper','main')
HEADER = struct.Struct('>4s6I')


def components(data,dy,side):
    hyper = parse_hyper(data,dy,side)
    additional = 0 if dy == 1 else 5
    start = 4+additional
    h,w,zh,zw,nh,nz = struct.unpack_from('>6I',data,start)
    offset = HEADER.size+additional
    assert h==w==side and zh==zw==side//64
    assert hyper==data[offset+nh:offset+nh+nz]
    sizes = dict(framing=offset,plan=nh,hyper=nz,main=len(data)-offset-nh-nz)
    assert sum(sizes.values())==len(data) and min(sizes.values())>0
    return sizes,hyper


def summarize(data, table):
    meta = load(table/'audit.json')
    assert len(meta['splits'])==1
    split,=meta['splits']
    assert meta['splits'][split]['files']['rows.json']==sha((data/'rows.json').read_bytes())
    stats = {r['method']:r for r in read(table/'summary.csv')}
    groups, seen = {}, {}
    totals = {}
    for row in read(table/'details.csv'):
        k,n = row['method'], row['name']
        if k=='A':
            continue
        prefix = Path(n).stem
        blob = (data/'frames'/(prefix+'_'+k+'.flx')).read_bytes()
        assert len(blob)==int(row['size']) and sha(blob)==row['sha']
        sizes,z = components(blob,meta['quantization'],meta['side'])
        if k=='L':
            assert n not in seen
            seen[n]=(z,len(blob))
        left, original = seen[n]
        assert z==left and len(blob)<=original
        if k not in groups:
            groups[k]=set()
            totals[k]=dict(method=k,images=0,bytes=0,**{a:0 for a in FIELDS},
                shorter=0,equal=0,longer=0,second_encodes=0,discarded=0,excess_total=0,
                excess_max=0,delta_min=0,delta_max=None,preguard_bytes=0)
        assert n not in groups[k]
        groups[k].add(n)
        t=totals[k]
        t['images']+=1
        t['bytes']+=len(blob)
        for field,size in sizes.items():
            t[field]+=size
        delta=len(blob)-original
        t['delta_min']=min(t['delta_min'],delta)
        t['delta_max']=max(t['delta_max'],delta) if t['delta_max'] is not None else delta
        t['shorter']+=int(delta<0)
        t['equal']+=int(delta==0)
        t['longer']+=int(delta>0)
        trial=int(row['trial_bytes'] or 0)
        assert (trial>0)==(row['reason'] in ('accepted','bytes'))
        assert (trial>original)==(row['reason']=='bytes')
        if trial:
            t['second_encodes']+=1
        if trial>original:
            assert len(blob)==original
            t['discarded']+=1
            t['excess_total']+=trial-original
            t['excess_max']=max(t['excess_max'],trial-original)
        t['preguard_bytes']+=trial or original
    assert list(seen)==meta['splits'][split]['names']
    for k,t in totals.items():
        assert groups[k]==groups['L']
        assert t['images']==meta['images'] and t['longer']==0
        assert t['excess_total']==t['preguard_bytes']-t['bytes']
        assert t['bytes']==int(stats[k]['bytes']) and t['discarded']==int(stats[k]['fallback_bytes'])
        assert t['hyper']==totals['L']['hyper'] and t['framing']==totals['L']['framing']
        for key in ('bytes','plan','main','preguard_bytes'):
            t['delta_'+key]=t[key]-totals['L'][key]
        assert t['delta_plan']+t['delta_main']==t['delta_bytes']
    return list(totals.values())


def run(frames,root,out):
    rows=[]
    for key in ('test','q075','q0875','q1125','q125','q150','IRSTD-1K','SIRST'):
        ext=key in ('IRSTD-1K','SIRST')
        data=frames/('external' if ext else key)/(key if ext else 'test')
        records=summarize(data,root/key)
        rows.extend(dict(run=key,**r) for r in records)
        print(key,[(r['method'],r['delta_bytes'],r['discarded']) for r in records[:4]])
    out.mkdir(exist_ok=True,parents=True)
    write_table(out/'byte_parts.csv',rows)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('frames',type=Path)
    p.add_argument('--root',type=Path,default=RESULTS/'dynamic-1227')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    run(a.frames,a.root,a.out or a.root/'rates')
