"""Render a standalone training and evaluation report using verified tables."""
import argparse
import csv
import json
from pathlib import Path


def read(file):
    return json.loads(file.read_text())


def numeric(v):
    try:
        return float(v)
    except ValueError:
        return v


def tab(file):
    with file.open(encoding='utf-8') as src:
        return [{k:numeric(v) for k,v in row.items()} for row in csv.DictReader(src)]


def render(root, file, preview=False):
    source = Path(__file__).with_name('fraction_report.html').read_text()
    curves=tab(root/'training.csv')
    scores=tab(root/'scores.csv')
    if preview:
        winner=max(curves,key=lambda r:r['val32_gain_db'])['model']
    else:
        lock=read(root/'frozen_selection.json')
        winner=lock['primary']
        measurement=read(root/'measurements.json')
        assert measurement['test_images']==664 and measurement['oversized']==0
        assert len(curves)==6 and winner==max(curves,key=lambda r:r['val32_gain_db'])['model']
    data=dict(main=winner,train=curves,scores=scores,probe=tab(root/'fixed_probe.csv'),
              overlap=[r for r in tab(root/'state_overlap.csv') if r['round']=='all'],
              parent_mae=read(root/'parent/stop.json')['mae'])
    for key in ('fixed_length','paired_lengths','stop_cross','switch','epoch_length','mix_by_round','image_sensitivity','subset_stability'):
        data[key]=tab(root/(key+'.csv'))
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('</','<\\/')
    assert source.count('__EVIDENCE__')==1
    file.write_text(source.replace('__EVIDENCE__',payload),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('file',type=Path)
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    render(a.root,a.file,a.preview)
