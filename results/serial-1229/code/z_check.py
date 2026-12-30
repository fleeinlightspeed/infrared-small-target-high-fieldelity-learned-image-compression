"""Check actual synthesis, byte trials and the number of candidates in Z arms."""
import numpy as np,sys,json
from report import ROOT,read,save_csv,load
from check_legacy import hashfile
def check(name):
    d=ROOT/'runs'/name
    c=read(d/'external.json')
    l,r=load(name,'hold')
    m=read(d/'hold'/'verified.json')['metrics']
    kind=c.get('kind','student')
    def avg(field):
        return np.mean([a.get(field,0) for a in r])
    for a,b in zip(r,l):
        assert a['size']<=b['size'] and len(a['batch_sizes'])==a['synth_calls']
        assert a['reconstructions']==sum(a['batch_sizes'])
        assert a['tries']<=c.get('tries',12)
        if kind=='student':
            assert a['reconstructions']==0 and a['tries']==len(a['trial_sizes'])
            assert a['planned']+a['no_ops']==a['passes']==len(a['actions'])<=c['steps']
            assert a['repeat_moves']<=a['planned']
            if a['reason']=='accepted':assert a['size']==a['trial_sizes'][-1]
            else: assert a['sha']==b['sha']
        if kind in ('z','z_old'):
            assert a['measured']==a['reconstructions']
            trials=a['batch_sizes'].count(24)
            assert a['synth_calls']==2*trials+1 and trials<=c['steps']
            assert a['reconstructions']==trials*25+1
            if c['steps']==1 and trials: assert a['batch_sizes']==[1,1,24]
            assert abs(a['seconds']-a['original_setup']-a['search_seconds'])<1e-6
    stats=dict(arm=name,kind=kind,steps=c['steps'],gain=m['gain'],ms=m['ms'],ms50=m['ms50'],worse=m['worse'],
            edit_ms=1000*avg('edit_seconds'),synthesis=m['synth'],calls=avg('synth_calls'),max_synth=m['max_synth'],
            tries=avg('tries'),max_tries=max(a['tries'] for a in r),edits=m['edits'],L_equal=m['L_equal'],
            decisions=m['choices'],initial_or_full=avg('proxy_calls'),delta=avg('joint_calls'),repeat_moves=avg('repeat_moves'),
            no_ops=avg('no_ops'),path_only=c.get('path_only'),pool=avg('history_size'),offpath_accepted=sum(x.get('reason')=='accepted' and x.get('on_path')==False for x in r))
    print(name,'{gain:+.4f} {ms:.1f}ms, edits time {edit_ms:.1f}ms, accepted edits {edits:.2f}, trials {tries:.2f}/{max_tries} synth {synthesis:.1f} in {calls:.1f} calls, off-path {offpath_accepted}'.format(**stats))
    (d/'z_audit.json').write_text(json.dumps(stats,indent=1))
    save_csv(ROOT/'z_checked.csv',[read(f) for f in sorted((ROOT/'runs').glob('*/z_audit.json'))])
if __name__=='__main__':check(sys.argv[1])
