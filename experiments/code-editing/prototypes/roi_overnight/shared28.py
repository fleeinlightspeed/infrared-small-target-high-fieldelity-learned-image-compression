"""Fixed protocol for the overnight FTIC-L run. No dataset loaded on import."""
import json
import os
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'roi_markov'
ROOT=HERE.parents[1]
sys.path[:0]=[str(PREV),str(HERE.parent/'roi_joint'),str(HERE.parent/'roi_policy_v1'),str(ROOT/'src')]
from labels import groups,digest,FROZEN_SHA
from markov import from_checkpoint,unpack
from targets import scene_input

CAP=32
EPOCHS=30
ROUNDS=6
P_SHA='98febbf1ee66af4cf10a5b2077de31d0e2995081639c6b481bdbf935622838e4'
BASE=Path(os.getenv('BASE','/FLIC/distill-z1/roi-markov-1227/g32-v1'))
WORK=Path(os.getenv('WORK','/FLIC/distill-z1/roi-random-grpo-1228/primary'))
CACHE=BASE/'encoded'
SOFT=BASE/'soft'
CONFIG=ROOT/'refs/frozen.json'
POINTS=(0,1,2,4,8,12,16,20,24,28,32)
def read(f):
    return json.loads(Path(f).read_text())
def write(file,record):
    file=Path(file)
    file.parent.mkdir(exist_ok=True,parents=True)
    temp=file.with_suffix('.part')
    temp.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2))
    temp.replace(file)
def bind(f,data):
    if f.exists():
        assert read(f)==data,f
    else:
        write(f,data)
def save(file,record):
    temp=file.with_suffix('.part')
    torch.save(record,temp)
    temp.replace(file)
def load(file):
    return torch.load(file,weights_only=True,map_location='cpu')
def stamp(*items):
    print(time.strftime('%Y-%m-%dT%H:%M:%S%z'),*items,flush=True)
def folder(i):
    assert 1<=i<=ROUNDS
    return WORK/f'C{i:02d}'
def split80():
    g=groups()
    labels=read(CACHE/'labels.json')
    fit=[n for n in g['fit'] if labels[n]['moves']]
    val=g['val']+g['hold']
    assert len(fit)==563 and len(val)==len(set(val))==80
    assert not set(fit).intersection(val)
    return fit,val
def rollout_source(i):
    if i==1:
        f=BASE/'stop/chosen.pt'
        assert digest(f)==P_SHA
        return f
    prev=folder(i-1)
    lock=read(prev/'selection.json')
    f=prev/'policy'/('epoch_%03d.pt'%lock['best'])
    assert digest(f)==lock['best_sha']
    return f
def fix_precision():
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
