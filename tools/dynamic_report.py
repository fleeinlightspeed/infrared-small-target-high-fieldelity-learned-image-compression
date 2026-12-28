"""Assemble a self-contained Chinese research report from independently audited tables."""
import argparse
import base64
import csv
import json
import math
from pathlib import Path

from dynamic_figures import method
from verify_overnight import RESULTS, load, sha

MEMBERS = ('S24','R2','R4')
RAWS = ('name','method','scope','reference','reason','subset','run','path','case','weight','frame','model','stage')


def number(v):
    if not v:
        return None
    try:
        x = float(v)
    except ValueError:
        return v
    if not math.isfinite(x):
        return None
    return int(x) if x.is_integer() else round(x,9)


def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            yield {k:v if k in RAWS else number(v) for k,v in r.items()}


def index(p):
    return {v['method']:v for v in rows(p/'summary.csv')}


def gains(p):
    return {v['method']:v for v in rows(p/'contrasts.csv') if v['reference']=='L'}


def diagram(text):
    return 'data:image/svg+xml;base64,'+base64.b64encode(text.encode()).decode()


def payload(root, evidence, preview):
    table = root/('preformal' if preview else 'test')
    audit = load(table/'audit.json')
    assert audit['sha256']==sha((root/'frozen.json').read_bytes())
    stats = index(table)
    ls = gains(table)
    n = audit['images']
    assert stats['L']['images']==n
    points = {}
    for r in rows(table/'details.csv'):
        if r['method'] in ('L', *MEMBERS):
            points.setdefault(r['name'],{})[r['method']]=r
    assert len(points)==n
    images = {}
    for k in MEMBERS:
        values=[]
        for name,item in points.items():
            b,r = item['L'],item[k]
            d = 10*math.log10(b['sse']/r['sse'])
            assert b['size']>=r['size']
            values.append([name,round(d,7),r['size']-b['size'],r['edits'],r['reason'],
                           b['size'],r['target'],r['planned'],r['attempted']])
        images[k] = sorted(values,key=lambda x:(x[1],x[0]))
        assert sum(row[2] for row in values)==ls[k]['extra_bytes']
    pairs = {}
    for r in rows(table/'contrasts.csv'):
        if r['reference'] in ('L','A','C16','C32','S24','R2','R4','S32','Teacher24','Distill24','Rule24'):
            pairs.setdefault(r['reference'],{})[r['method']] = [r[k] for k in
                ('gain','lo','hi','extra_bytes','bg_gain','better','same','worse','shorter','over')]
    train = list(rows(root/'training/history.csv'))
    learning = [dict(epoch=v['epoch'],stage=v['stage'],selected=v['best']=='True',score=v['score'])
                for v in train if (v['model'],v['stage']) in [('align','distill'),('linear','grpo')]]
    assert len(learning)==26
    data = dict(n=n, preview=preview, sha=audit['sha256'], images=images, stats=stats, gains=ls,
                pairs=pairs, learning=learning, method=diagram(method(True)),
                repeats={v['group']:v for v in rows(root/'repeats/repeats.csv')})
    if preview:
        return data
    assert n==664 and all(v['over']==0 for k,v in ls.items() if k!='A')
    assert all(all(row[k]==664 for k in ('sha','luma_sha','size')) for row in rows(table/'controls.csv'))
    data['adoption'] = list(rows(table/'adoption.csv'))
    data['dist'] = {v['method']:v for v in rows(table/'distribution.csv')}
    data['subgroups'] = [v for v in rows(table/'subgroups.csv') if v['weight']=='instance' and
                         v['method'] in ('L', *MEMBERS)]
    data['seeds'] = list(rows(table/'seeds.csv'))
    data['history'] = list(rows(table/'history.csv'))
    data['refPairs'] = list(rows(table/'history_pairs.csv'))
    data['detection'] = {v['method']:v for v in rows(table/'detection.csv') if v['scope']=='all664'}
    data['edges'] = list(rows(root/'edges/summary.csv'))
    data['edgeDelta'] = list(rows(root/'edges/changes.csv'))
    data['timing'] = list(rows(root/'timing/profile.csv'))
    data['backbone'] = [v for v in rows(root/'timing/transforms.csv') if v['scope']=='total_ms']
    assert [r['images'] for r in data['backbone']]==[83,664,83,83]
    data['verified'] = [r for r in rows(root/'timing/transform_cost.csv') if r['stage']=='verified']
    data['accelerated'] = list(rows(root/'timing/accelerated.csv'))
    assert len(data['accelerated'])==7
    data['profiles'] = list(rows(root/'seam/summary.csv'))
    assert len(data['profiles'])==12
    parity = list(rows(root/'timing/step_parity.csv'))
    assert len(parity)==204 and {r['steps'] for r in parity}==set(range(33))
    data['parity'] = len(parity)
    data['matches'] = list(rows(root/'timing/test_pairs.csv'))
    data['macs'] = {v['method']:v for v in rows(table/'policy_macs.csv')}
    data['deploy'] = list(rows(root/'timing/deploy.csv'))
    assert {(v['run'],v['method']):v['images'] for v in data['deploy']} == {
        **{('test',k):664 for k in MEMBERS}, ('q125','S24'):64,
        **{('IRSTD-1K',k):16 for k in MEMBERS}, ('SIRST','S24'):34}
    data['rotation'] = list(rows(root/'timing/rotation.csv'))
    data['coverage'] = list(rows(root/'support/support.csv'))
    data['external'] = {k:{'summary':index(root/k),'gains':gains(root/k)}
                        for k in ('IRSTD-1K','SIRST')}
    data['rates'] = list(rows(root/'rates/points.csv'))
    data['bd'] = list(rows(root/'rates/pchip.csv'))
    data['high'] = {v['method']:v for v in rows(root/'rates/adjacent.csv') if v['fine']==.75}
    assert set(data['high'])=={'L', *MEMBERS} and all(v['coarse']==.875 for v in data['high'].values())
    data['wire'] = {v['method']:v for v in rows(root/'rates/byte_parts.csv') if v['run']=='test'}
    for fig in ['rates','results','transfer','adoption','choices','edges']:
        data[fig+'Figure'] = diagram((root/'figures'/(fig+'-zh.svg')).read_text())
    cases = load(evidence/'cases/cases.json')
    assert cases['lock']==audit['sha256'] and len(cases['cases'])==8
    windows = list(rows(table/'case_windows.csv'))
    assert len(windows)==40
    for example in cases['cases']:
        name = example['name']
        for k,r in example['data'].items():
            assert any(w['case']==example['kind'] and w['name']==name and w['method']==k and
                       w['sha']==r['sha'] and w['bytes']==r['size'] for w in windows)
    missed = load(evidence/'missed/instances.json')
    crops = list(rows(table/'missed_windows.csv'))
    assert len(missed['cases'])==18 and len(crops)==90 and missed['lock']==audit['sha256']
    for c in missed['cases']:
        for k,item in c['data'].items():
            assert any(w['case']==c['kind'] and w['object']==c['id'] and w['method']==k
                and w['name']==c['name'] and w['sha']==item['sha'] and
                math.isclose(w['sse'],item['object_sse'],abs_tol=1.e-8) for w in crops)
    data['cases'] = cases['cases'] + missed['cases']
    data['conditional'] = {r['subset']:r for r in rows(root/'mechanism/conditional.csv')}
    data['paths'] = list(rows(root/'mechanism/alternatives.csv'))
    data['origins'] = [r for r in rows(root/'mechanism/origin.csv') if r['method']=='best_predicted']
    data['trace'] = load(root/'mechanism/summary.json')
    dev = [v for v in rows(root/'endpoint/summary.csv') if v['scope']=='dev80']
    assert len(dev)==6 and all(v['images']==80 and v['over']==0 for v in dev)
    assert {v['method'] for v in dev} == {'last','peak','bitmap','bits','calibrated','all_trials'}
    checks = list(rows(root/'endpoint/verified.csv'))
    chosen, = [v for v in dev if v['method']=='calibrated']
    assert len(checks)==80 and all(r['checks']<=1 and r['trials']<=1 for r in checks)
    assert len({v['name'] for v in checks})==80 and all(v['name'] not in points for v in checks)
    assert sum(v['size'] for v in checks)==chosen['bytes']
    data['endpoint'] = dev
    data['gate'] = {v['method']:v for v in rows(root/'endpoint/brier.csv') if v['scope']=='dev80'}
    data['endGroups'] = [v for v in rows(root/'endpoint/adoption.csv') if v['scope']=='dev80']
    assert len(data['gate'])==3 and len(data['endGroups'])==4 and sum(v['images'] for v in data['endGroups'])==80
    data['verified_trials'] = sum(r['trials'] for r in checks)
    data['rateFiles'] = [r for r in rows(root/'rates/byte_parts.csv') if
                         r['method'] in MEMBERS and r['run'] in {u['run'] for u in data['rates']}]
    assert len(data['rateFiles'])==18 and all(r['longer']==0 for r in data['rateFiles'])
    selected = {c['name']:[] for c in data['cases']}
    for r in rows(root/'mechanism/decisions.csv'):
        if r['name'] in selected and r['choice']:
            selected[r['name']].append({k:r[k] for k in ('step','position','delta','choice',
                'rank','freeze','target_gain','bit_estimate','measured_bits','saving','guard','within')})
    data['traces'] = selected
    return data


def write(root,evidence,out,preview=False):
    data = payload(root,evidence,preview)
    template = Path(__file__).with_name('dynamic_report.html').read_text()
    raw = json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    assert template.count('@@PAYLOAD@@')==1 and '</script' not in raw.lower()
    result = template.replace('@@PAYLOAD@@',raw)
    out.write_text(result,encoding='utf-8')
    print(out,out.stat().st_size,sha(out.read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=RESULTS/'dynamic-1227')
    p.add_argument('--evidence',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--preview',action='store_true',help='Internal layout test on the three development files')
    a=p.parse_args()
    if not a.preview and not a.evidence:
        p.error('Need --evidence with the measured case windows')
    write(a.root,a.evidence,a.out,a.preview)
