"""Summarize time components from an isolated, cached, no-update GPU profile."""
from argparse import ArgumentParser
from pathlib import Path

from audit_block_grpo import load,digest,write,schedule,close


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    x=load(root/'timing/timing.json')
    assert x['source']==digest(Path(__file__).with_name('profile_block_path.py'))
    config=load(root/'A4/config.json')
    assert [r['name'] for r in x['hold']]==config['hold']
    plan=schedule(config)[0]
    fit=x['fit']
    assert len(fit)==64 and [r['name'] for r in fit]==[p[0] for p in plan[:64]]
    for row in fit:
        assert row['encodes']<=row['file_candidates'] and row['file_candidates']+row['unmodified']==8
        assert 0<=row['encode_s']<=row['delivery_s']<=row['feedback_s']<=row['group_s']
        close(row['rollout_s']+row['feedback_s'],row['group_s'])
    sum_fit=lambda k:sum(r[k] for r in fit)
    sum_hold=lambda k:sum(r[k] for r in x['hold'])
    training=sum_fit('group_s')
    validation=x['validation_s']
    assert all(r['calls']==0 for r in x['hold'])
    anchors=load(root/'A4/hold-00.json')
    same=sum(r['sha']==a['sha'] for r,a in zip(x['hold'],anchors,strict=True))
    rows=[]
    def record(phase,total,count,parts):
        close(sum(t for _,t in parts),total)
        for label,t in parts:
            assert 0<=t<=total
            rows.append(dict(phase=phase,observations=count,part=label,seconds=t,per_unit_ms=1000*t/count,
                             fraction=t/total,total_s=total))
    record('fit_parent_group',training,len(fit),[
        ('rollout',sum_fit('rollout_s')),('FLX1_encode',sum_fit('encode_s')),
        ('delivery_overhead',sum_fit('delivery_s')-sum_fit('encode_s')),
        ('real_synthesis_and_reward',sum_fit('feedback_s')-sum_fit('delivery_s'))])
    encode=sum(x['validation_encode'])
    decode=sum_hold('decode_seconds')
    verify=sum_hold('verify_seconds')
    record('validation_image',validation,len(x['hold']),[
        ('FLX1_encode',encode),('decode',decode),('extra_inverse_check',verify),
        ('other_validation',validation-encode-decode-verify)])
    write(out/'timing.csv',rows)
    print('Profile. Training candidate encodes:',sum_fit('encodes'),
          'validation candidate encodes:',len(x['validation_encode']),
          'validation replays matching A0:',same,'/ 64, repeated:',x['repeat_matches'])
    for row in rows:
        print(row['phase'],row['part'],round(row['fraction']*100,2),'%',round(row['per_unit_ms'],3),'ms')
    return rows


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.root,a.out)
