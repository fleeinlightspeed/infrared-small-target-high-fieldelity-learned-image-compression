"""Prespecified test contrasts. Same weights, no selection or fitting."""
import sys,json,csv
import numpy as np
from report import ROOT,load,read,save_csv,compare,aligned,vector,ratio
from factors import contrast
from risk import make
def testid(k):
    return dict(E00='E01',E02='C02',E03='C03',E04='C04').get(k,'C'+k)
def rows(name):
    with (ROOT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def factors(split):
    for task in ['actor_delta','spatial','schedule']:
        src='factor_'+task
        items=[]
        for old in rows(src+'.csv'):
            w=json.loads(old['weights'])
            if split=='test':w={testid(k):v for k,v in w.items()}
            if not all((ROOT/'runs'/k/split/'verified.json').is_file() for k in w):continue
            m=contrast(w,split)
            if split=='hold':assert abs(m['value']-float(old['value']))<1e-10
            d=dict(factor=task,name=old['contrast'],split=split,dev=float(old['value']),**m)
            items.append(d)
            print(task,d['name'],'{value:+.4f} [{lo:+.4f},{hi:+.4f}]'.format(**d))
        if items:save_csv(ROOT/(src+'_'+split+'.csv'),items)
def pairset(split,strict=False):
    ps=[('E00','E02'),('E03','E04'),('E00','E03'),('E02','E04'),('E00','E04'),
        ('E00','W01'),('E03','W06'),('E02','W07'),('E04','W04'),
        ('E00','I02'),('E00','I03'),('E00','I04'),('I02','I01'),('I04','I01'),('I03','I06'),
        ('E00','P01'),('E00','D03'),('E00','D05'),('D05','D06'),('E00','D08'),('D03','U04'),
        ('G02','G01'),('G03','G02'),('G04','G03'),('G05','G01'),('G06','G05'),
        ('H01','G05'),('H02','G06'),('H01','E04'),('H02','E04'),('H01','H02')]
    pairs=[];info={}
    ids=['E00']+[read(p)['source'] for p in sorted((ROOT/'assets').glob('*-frozen.json'))]
    if strict:assert len(ids)==len(set(ids))==39
    for x in ids:
        k=x if split=='hold' else testid(x)
        vf=ROOT/'runs'/k/split/'verified.json'
        if not vf.is_file():
            if strict:raise ValueError(k)
            continue
        rec=read(vf)
        m=rec['metrics'];risk=make(k,split)
        assert k==m['arm'] and m['oversize']==0 and m['synth']==0
        d=rec['contrasts'].get('E00' if split=='hold' else 'E01',{})
        info[k]=dict(source=x,**m,vs_orig=d.get('delta',0.),vs_low=d.get('lo',0.),vs_high=d.get('hi',0.),
                     pass_image=d.get('lo',0.)>=-.10,**{z:risk[z] for z in ('win','same','lose','down1','mean_image',
                     'median','low_p10','high_L_sse_gain','global_up_over_1pct')})
    for a,b in ps:
        k,t=(a,b) if split=='hold' else (testid(a),testid(b))
        if k not in info or t not in info:
            if strict:raise ValueError((k,t))
            continue
        l,ra=load(k,split);m,rb=load(t,split);aligned(l,m,True)
        cm=compare(rb,ra)
        pairs.append(dict(arm=k,reference=t,split=split,**cm))
    save_csv(ROOT/('key_comparisons_'+split+'.csv'),pairs)
    save_csv(ROOT/('final_'+split+'.csv'),list(info.values()))
    print(len(info),'complete',split,'arms',len(pairs),'paired checks')
if __name__=='__main__':
    s=sys.argv[1];factors(s);pairset(s,'--strict' in sys.argv)
