"""Read-only independent check of archived R4 first actions; NO Z labels or model fitting."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from z_pilot_eval import spearman, write_table


def check(item):
    # ZZ and ZO are the zero- and one-observation scoring paths on the same bank.
    # Neither is the Z search algorithm.
    d = item['methods']
    base = d['L']['roi_sse']
    truth = {(k,s):roi for k,s,_,roi in item['probes']}
    assert len(truth)==len(item['probes'])
    tables = {t:{(k,s): (est,logit) for k,s,ok,rate,est,logit,save in d[t]['pool'] if ok}
              for t in ['ZZ','ZO']}
    assert tables['ZZ'].keys()==tables['ZO'].keys()
    ids = sorted(tables['ZZ'])
    values = np.array([0.]+[(base-truth[key])/(base+1.) for key in ids])
    opt = float(values.max())
    gap = float(opt-np.sort(values)[-2])
    out = dict(name=item['name'],n=len(ids),base=base,opt=opt,gap=gap,
               relative_gap=gap/opt if opt>0 else None,
               near5=int((values[1:]>=.95*opt).sum()) if opt>0 else 0,
               near10=int((values[1:]>=.90*opt).sum()) if opt>0 else 0,
               random=float(values.mean()))
    for tag,mode in [('A0','ZZ'),('proxy','ZZ'),('observed','ZO')]:
        if tag=='proxy':
            scores = np.array([0.]+[-tables[mode][i][0] for i in ids])
        else:
            scores = np.array([d[mode]['stop_logit']]+[tables[mode][i][1] for i in ids])
        order = np.argsort(-scores,kind='stable')
        if tag!='proxy':
            a = d[mode]['actions'][0]
            logged = 1+ids.index(tuple(a[0])) if a else 0
            assert np.isclose(scores[logged], scores[order[0]],atol=1.e-6)
            assert logged==order[0]
        val = float(values[order[0]])
        top5 = float(values[order[:5]].max())
        out.update({tag+'_hit':int(val>=opt-1.e-7),tag+'_hit5':int(top5>=opt-1.e-7),
                    tag+'_regret':opt-val,tag+'_gain':val,tag+'_harmful':int(val<0),
                    tag+'_rho':spearman(scores[1:],values[1:]),
                    tag+'_best5':max(0.,top5)})
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    raw=(a.source/'rows.json').read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    assert digest==json.loads((a.source/'audit.json').read_text())['rows']
    items=json.loads(raw)
    assert len(items)==64 and len({r['name'] for r in items})==64
    assert sum(len(r['probes']) for r in items)==11265
    rows=[check(i) for i in items]
    assert sum(r['n'] for r in rows)==8146
    stats={'source_sha256':digest,'kind':'archived R4 first-step measured ROI only; no Z teacher',
           'n':len(rows),'candidates':sum(r['n'] for r in rows)}
    positive=[r for r in rows if r['opt']>0]
    stats.update(positive=len(positive),second_within_5pct=sum(r['near5']>=2 for r in positive),
                 second_within_10pct=sum(r['near10']>=2 for r in positive),
                 median_relative_gap=float(np.median([r['relative_gap'] for r in positive])))
    for key in rows[0]:
        if key not in ('name','relative_gap','near5','near10','base','n'):
            stats[key]=float(np.mean([r[key] for r in rows]))
    rng=np.random.default_rng(122843)
    ix=rng.integers(64,size=(5000,64))
    for b in ('random','proxy_gain','observed_gain'):
        delta=np.array([r['A0_gain']-r[b] for r in rows])
        stats['A0_minus_'+b]=[float(delta.mean()),*np.quantile(delta[ix].mean(1),[.025,.975]).tolist()]
    a.out.mkdir(exist_ok=True,parents=True)
    write_table(a.out/'archive_first_step.csv',rows)
    txt=json.dumps(stats,indent=2,allow_nan=False)
    (a.out/'archive_summary.json').write_text(txt+'\n')
    print(txt)


if __name__=='__main__':
    main()
