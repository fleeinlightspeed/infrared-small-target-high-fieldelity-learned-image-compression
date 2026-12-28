"""Frozen split and labels for teacher forcing. No image or GT access here."""
from pathlib import Path
import csv
import json
from hashlib import sha256
from collections import defaultdict

SPLIT_SHA = '344d8745d0b4ac5bc7b1c700a3ddbf96922dbafb5ccc0c97d1f1bbbde424ff7d'
FROZEN_SHA = '5079b32ddbe6e76baf05be0e46d07f9d5a9c0937bbd71cd71a8407e137ba940b'
HISTORY_SHA = 'a5fa529477600778f8c4c0701edd7eb99345c0dcf06f421072232290aae9a655'
REFERENCE_SHA = 'b3c7a209a2d607b5e7ea28d6202d84f5175c52e06e1d09bf43028b1b7aa64144'


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def groups(split='large/split.json'):
    assert digest(split) == SPLIT_SHA
    names = json.loads(Path(split).read_text())
    fit, val, hold = names['train'][:583], names['val'], names['train'][583:]
    assert (len(fit), len(val), len(hold)) == (583, 16, 64)
    assert len(set(fit + val + hold)) == 663
    return {'fit':fit, 'val':val, 'hold':hold}


def labels(info, history):
    """Only teach a voluntary STOP if neither a guard nor truncation changed the prefix."""
    reason = info['reason']
    assert reason in ('accepted', 'quality', 'bytes', 'stop')
    chosen = int(info['attempted']) if reason == 'accepted' else 0
    assert chosen <= len(history) == int(info['path_edits']) <= 32
    assert len(set(m['position'] for m in history)) == len(history)
    assert all(0 <= m['position'] < 320*256 and m['delta'] in (-1,1) for m in history)
    moves = [[int(m['position']), int(m['delta'])] for m in history[:chosen]]
    stop = (reason in ('accepted','stop') and bool(info['stopped']) and
            not info['selected_earlier'] and chosen == int(info['planned']) == len(history)
            and chosen < 32)
    return dict(moves=moves, stop=stop, reason=reason, planned=int(info['planned']),
                visited=len(history), earlier=bool(info['selected_earlier']))


def read_dev(paths, reference):
    """Join only historical actions and packet identifiers, never errors or GT scores."""
    assert digest(paths)==HISTORY_SHA and digest(reference)==REFERENCE_SHA
    with Path(reference).open(encoding='utf-8-sig') as f:
        info = {(r['name'],r['method']):r for r in csv.DictReader(f) if r['method'] in ('gxfer','L')}
    by_image = defaultdict(list)
    with Path(paths).open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            assert row['method']=='gxfer' and int(row['step'])==len(by_image[row['name']])
            by_image[row['name']].append(row)
    out = {}
    for name,rows in by_image.items():
        a = info[name,'gxfer']
        base = info[name,'L']
        n = int(a['edits'])
        assert rows[0]['sha256']==base['sha'] and rows[n]['sha256']==a['sha']
        assert rows[n]['selected']=='True' and int(rows[n]['sent'])==n
        data = dict(a,stopped=a['stopped']=='True',selected_earlier=a['selected_earlier']=='True')
        path = [dict(position=int(row['position']), delta=int(row['delta'])) for row in rows[1:]]
        out[name] = dict(**labels(data,path), original_sha=base['sha'],teacher_sha=a['sha'],
                         size=int(a['size']),base_size=int(base['size']))
    assert len(out)==80 and sum(len(x['moves']) for x in out.values())==1510
    return out
