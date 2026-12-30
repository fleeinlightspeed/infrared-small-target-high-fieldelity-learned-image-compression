"""Compute paired target PSNR intervals from final packets. No model needed."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def combine(folders):
    groups = {}
    for path in folders:
        meta = json.loads((path/'config.json').read_text())
        names = meta['names']
        rows = json.loads((path/'rows.json').read_text())
        table = {}
        for row in rows:
            col = table.setdefault(row['method'], {})
            assert row['name'] not in col
            col[row['name']] = row
        assert all(list(col) == names for col in table.values())
        for k,col in table.items():
            for name,row in col.items():
                base = table['L'][name]
                assert row['size']<=base['size'] and row['target']==base['target']
                assert row['sse']>=0 and row['bg']>=0
                if row['edits']==0:
                    assert row['sha']==base['sha']
                if name in groups.setdefault(k,{}):
                    prev = groups[k][name]
                    for field in ('sha','sse','bg','size','luma_sha','reconstructions'):
                        assert prev[field]==row[field],(name,k,field)
                else:
                    groups[k][name] = row
    return groups


def stats(groups):
    names = list(groups['L'])
    n = len(names)
    def col(k,field):
        return np.asarray([groups[k][name][field] for name in names])
    def gain(x,y):
        return 10*np.log10(x/y)
    gt = col('L','target').sum()
    dist = col('L','sse')
    bkg = col('L','bg')
    size = col('L','size')
    rng = np.random.default_rng(1228)
    counts = rng.multinomial(n,np.ones(n)/n,size=5000)
    def ci(a,b):
        return np.percentile(gain(counts@a,counts@b),[2.5,97.5])
    for k,group in groups.items():
        assert set(group)==set(names), k
        y = col(k,'sse')
        byte = col(k,'size')
        rec = col(k,'reconstructions')
        ms = col(k,'seconds')*1000
        parent = k.split('_')[0]
        if parent not in groups:
            parent = 'L'
        ref = col(parent,'sse')
        diff_lo,diff_hi = ci(ref,y)
        lo,hi = ci(dist,y)
        reasons = col(k,'reason')
        yield dict(method=k,n=n,gt_pixels=gt,bytes=byte.sum(),bpp=8*byte.sum()/(65536*n),
                   over=(byte>size).sum(),target_dB=gain(gt*255**2,y.sum()),gain_dB=gain(dist.sum(),y.sum()),
                   lo95=lo,hi95=hi,reference=parent,delta_dB=gain(ref.sum(),y.sum()),
                   delta_lo95=diff_lo,delta_hi95=diff_hi,bg_delta_dB=gain(bkg.sum(),col(k,'bg').sum()),
                   mean_gs=rec.mean(),max_gs=rec.max(),mean_ms=ms.mean(),median_ms=np.median(ms),
                   p95_ms=np.percentile(ms,95),edits=col(k,'edits').mean(),
                   better=(y<dist).sum(),worse=(y>dist).sum(),same=(y==dist).sum(),
                   bytes_back=(reasons=='bytes').sum(),quality_back=(reasons=='quality').sum(),
                   full_limit_violations=((y+col(k,'bg'))>1.01*(dist+bkg)).sum(),
                   same_file_as_ref=(col(k,'sha')==col(parent,'sha')).sum())


def report(paths,out):
    rows = list(stats(combine(paths)))
    with out.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print('{method:22} {mean_gs:4.2f} {gain_dB:+6.3f} {delta_dB:+6.3f} {bg_delta_dB:+7.4f} {mean_ms:6.1f} {worse:3} {full_limit_violations:3}'.format(**r))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    report(a.folders,a.out)
