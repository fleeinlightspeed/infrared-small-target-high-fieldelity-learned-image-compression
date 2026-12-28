"""Archive all DAgger action distributions without optional teacher diagnostic tensors."""
import argparse
from pathlib import Path
import json
import torch
from markov import HERE
from labels import digest


def run(folder,output):
    meta=json.loads((folder/'manifest.json').read_text())
    done=json.loads((folder/'complete.json').read_text())
    assert done['manifest']==digest(folder/'manifest.json')
    rows={}
    for group in meta['groups']:
        stops=count=0
        for file in sorted((folder/group).glob('*.pt')):
            rec=torch.load(file,map_location='cpu',weights_only=True)
            assert rec['student']==meta['student'] and rec['name'] in meta['names']
            assert rec['name'] not in rows
            out={k:v for k,v in rec.items() if k not in ('grad','error')}
            out['group']=group
            rows[out['name']]=out
            count+=len(out['times'])
            stops+=int(out['stop'].sum()) if 'stop' in out else 0
        assert count==done['totals'][group]['states']
        assert stops==done['totals'][group]['stops']
    assert set(rows)==set(meta['names'])
    torch.save(rows,output)
    print('Packed',len(rows),output,digest(output),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    run(a.folder,a.output)
