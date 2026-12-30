"""Run one verified, zero-synthesis FTIC-L encoder. Only a binary prediction is required."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from PIL import Image
from reduced_infer import Encoder
from runtime import Step,CheckedGraph,graph,padded

ROOT=Path(__file__).resolve().parents[1]
def open_encoder(name):
    if not name.isalnum() or not (ROOT/'plans'/name).is_dir():
        raise ValueError('Unknown encoder '+name)
    cfg=ROOT/'plans'/name
    enc=Encoder(cfg/'manifest.json',cfg/'suite.json',name,ROOT,fast=False)
    if enc.opts.mode in ('rule','teacher'):
        enc.actor=Step(enc.actor).eval()
        enc.opts=replace(enc.opts,mode='dynamic')
    if enc.opts.mode!='dynamic': raise ValueError('Unsupported actor')
    graph.padded=padded
    enc.actor=CheckedGraph(enc.actor)
    enc.fast=True
    enc.omit_synthesis()
    if hasattr(enc.model.net,'g_s'): raise RuntimeError('Unexpected synthesis network')
    return enc

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',required=True,choices=sorted(f.name for f in (ROOT/'plans').iterdir() if f.is_dir()))
    for arg in ('image','prediction','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args()
    if not __debug__: raise RuntimeError('Enable assertions')
    enc=open_encoder(a.method)
    with Image.open(a.prediction) as im:
        mask=np.array(im.convert('L'))
    data,metrics=enc.compress(a.image.read_bytes(),mask)
    assert metrics['reconstructions']==0 and len(data)<=metrics['baseline_bytes']
    with a.out.open('xb') as f: f.write(data)
    print(json.dumps(metrics,allow_nan=False))

if __name__=='__main__':main()

