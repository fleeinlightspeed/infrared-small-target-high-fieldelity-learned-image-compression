"""Build a single-file, offline HTML report from verified CSVs and run locks."""
import argparse
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def read(f):
    return json.loads(f.read_text())


def table(file):
    if not file.exists():
        return []
    def scalar(x):
        if x in ('',None):
            return None
        try:
            return float(x)
        except ValueError:
            return x
    with file.open(newline='',encoding='utf-8') as f:
        return [{k:scalar(v) for k,v in row.items()} for row in csv.DictReader(f)]


def render(root,folder,output):
    data={k:table(folder/(k+'.csv')) for k in (
        'files','collection','by_round','all_test','paired_arms','selection','selection_pairs',
        'random_only_selection','teacher_fit','same_start','forced_lengths','stop_offsets',
        'training_grpo','influence_test','risk_by_size','action_locations','stopping_targets','teacher_relabels',
        'likelihood_vs_quality','grpo_exploration','grpo_by_depth','modules',
        'paired_rounds','checkpoint_sensitivity','validation_stop_source')}
    data['runs']={r['group']:table(root/r['group']/'audit_validation.csv') for r in data['by_round']}
    data['old']=read(root/'reference/previous_summary.json')['P_32']
    data['seed']=read(root/'rl_seed.json')['seed'] if (root/'rl_seed.json').exists() else None
    data['chosen']=read(root/'grpo/selection.json')['best'] if (root/'grpo/selection.json').exists() else None
    data['rules']={p.parent.name:read(p) for p in (root/'grpo').glob('*/config.json')}
    for x in data['rules'].values():
        for k in ('fit','validation','code'):
            x.pop(k,None)
    data['example']=read(folder/'example.json') if (folder/'example.json').is_file() else None
    source=(ROOT/'chart28.html').read_text()
    assert source.count('@@DATA@@')==1
    encoded=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    output.write_text(source.replace('@@DATA@@',encoded),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    render(args.root,args.folder,args.output)
