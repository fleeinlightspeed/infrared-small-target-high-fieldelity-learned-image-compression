"""Paired, image-level comparisons of the predeclared frozen student policies."""
from pathlib import Path
import argparse
import csv
import json
import math
from audit import bootstrap,load


def gain(x,y):
    return 10*math.log10(sum(x)/sum(y))


def run(root):
    names=load(root/'pair2_hold/config.json')['names']
    data={}
    for folder in load(root/'evaluation.json')['folders']:
        cfg=load(root/folder/'config.json')
        if cfg['group']!='hold':
            continue
        assert cfg['names']==names
        for r in load(root/folder/'rows.json'):
            key=(r['name'],r['method'])
            if key in data:
                assert key[1]=='L' and data[key]['sha']==r['sha']
            data[key]=r
    refs=load(root/'encoded/labels.json')
    with (root/'prior/hold.csv').open() as src:
        for row in csv.DictReader(src):
            if row['method']!='G32':
                continue
            n=row['image']
            assert row['sha256']==refs[n]['teacher_sha']
            data[n,'G32']=dict(sse=float(row['target_sse']),bg=float(row['bg_sse']),
                               size=int(row['sent_bytes']))
    def vals(method,field='sse'):
        return [data[n,method][field] for n in names]
    pairs=[('L','G32'),('L','P_32'),('R_32','P_32'),('T2_32','P_32'),('L','R_4'),
           ('C_32','S_32'),('A_32','D_32'),('M_32','R_32'),('R_32','G_32'),
           ('A_4','R_4'),('M_4','R_4'),('R_4','P_4'),('P_8','P_32'),('A_32','AP_32'),('AP_32','P_32'),('AP_8','P_8')]
    rows=[]
    for base,method in pairs:
        x,y=vals(base),vals(method)
        lo,hi=bootstrap(x,y)
        row=dict(reference=base,method=method,gain=gain(x,y),low=lo,high=hi,
                 bg_gain=gain(vals(base,'bg'),vals(method,'bg')),
                 bytes_delta=sum(vals(method,'size'))-sum(vals(base,'size')),
                 better=sum(a>b for a,b in zip(x,y)),worse=sum(a<b for a,b in zip(x,y)))
        rows.append(row)
        print(base,method,*(round(row[k],4) for k in ('gain','low','high','bg_gain','bytes_delta')),row['better'],row['worse'])
    with (root/'paired.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
