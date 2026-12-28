"""Frozen choices for the post-recovery diagnostic. Test outcomes never select a head."""
from pathlib import Path
import os
import sys
S=Path(os.environ.get('S',Path(__file__).resolve().parent.parent/'roi_overnight'))
sys.path.insert(0,str(S))
from shared28 import WORK,read,digest,bind
# Includes all eight validation-selected actors and the eight fixed-epoch controls.
BEST={'N02':16,'M02':3,'N01':3,'C01':9,'M01':13,'W01':26,'C02':3,'W02':8}
TIMES=(30,60,120,240)
EXTRA=(30,120,240)
ACTORS=[(t,r,BEST[t] if r=='best' else 30) for t in BEST for r in ('best','last')]
PRIMARY=('N02','best',16)
EXPROOT=WORK/'stop0950'
def name(row):
    return f'{row[0]}E{row[2]:02d}'
def spec(root):
    result=[]
    for t,rule,e in ACTORS:
        folder=root/t
        selection=read(folder/'selection.json')
        assert selection[rule]==e
        stamp=read(folder/'epochs'/f'epoch_{e:03d}.json')
        assert stamp['policy_sha']==selection[rule+'_sha']
        result.append(dict(group=t,rule=rule,epoch=e,action=stamp['action_sha'],
            policy60=stamp['policy_sha'],heads=stamp['head_sha'],data=stamp['endpoints_sha']))
    return dict(actors=result,train_times=list(TIMES),primary=name(PRIMARY),test_images=664,
        validation_images=80,training_images=563,seed=1729,batch_size=64,updates_per_epoch=9,
        cap=32,primary_change='120 minus 60, actual files, pooled GT target gain',
        other=['30 minus 60','240 minus 60'],primary_criterion='fixed before new STOP trials',
        actor_frozen=True,selection='original 60-epoch validation peak and fixed 30th actor per group',
        main_file_rule='revert to L if trial bytes exceed L; no GT or decoder in policy',
        notes='Historical test images. Do not select a deployment checkpoint using these test scores.')
