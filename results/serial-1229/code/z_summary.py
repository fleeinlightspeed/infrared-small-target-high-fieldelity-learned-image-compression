"""Link fixed-state score with autonomous delivery and speed, without selecting an arm."""
from report import ROOT,save_csv,compare,read,aligned,load,vector,ratio
from upstream_check import digest
import csv,numpy as np
def run():
    first,last='Z05','Z16'
    names=[f'Z{i:02}' for i in range(5,17)]
    ctrl=load('Z05','hold')[1]
    e0=load('E00','hold')[1]
    z1=read(ROOT/'runs/Z01/z_audit.json')
    labels=list(csv.DictReader((ROOT/'z_teacher_names.csv').open(encoding='utf-8-sig')))
    held=[v['name'] for v in labels if v['fold']=='hold']
    assert [v['name'] for v in ctrl[:8]]==held
    results=[]; contrasts=[]; overlaps=[]
    for name in names:
        l,x=load(name,'hold')
        aligned(x,ctrl)
        d=ROOT/'runs'/name
        cfg=read(d/'external.json')
        z=read(d/'z_audit.json')
        sub=read(d/'hold/verified.json')
        ref=sub['metrics']['parent']
        n=names.index(name)
        for h in list(dict.fromkeys([ref,'Z05','E00','Z01','Z02'])):
            if h==name:continue
            other=load(h,'hold')[1]
            for group,s in [('64',slice(None)),('previous8',slice(8)),('other56',slice(8,None))]:
                contrasts.append(dict(arm=name,reference=h,group=group,**compare(other[s],x[s])))
        c=compare(ctrl,x)
        cmp=compare(e0,x)
        k=read(d/'parent_check.json') if (d/'parent_check.json').exists() else None
        fit=read(ROOT/'zfits'/k[0]['kind']/'fit.json') if k else {}
        if k:assert fit['tensor_match'] and fit['updates']==280
        results.append(dict(arm=name,steps=cfg['steps'],fixed_avg=fit.get('fixed_avg'),
            late_avg=fit.get('late_avg'),late_harmful=fit.get('late_harmful'),
            n_shared=sum(p['common'] for p in k) if k else None,
            held8=ratio(vector(l[:8]).sum(),vector(x[:8]).sum()),
            other56=ratio(vector(l[8:]).sum(),vector(x[8:]).sum()),
            gain=z['gain'],gain_vs_rule=c['delta'],lo_rule=c['lo'],hi_rule=c['hi'],
            gain_vs_e00=cmp['delta'],lo_e00=cmp['lo'],hi_e00=cmp['hi'],ms=z['ms'],
            ratio_one_z=z['ms']/z1['ms'],mean_decisions=z['decisions'],
            repeat=z['repeat_moves'],no_ops=z['no_ops'],selected_offpath=z['offpath_accepted'],
            first_try=sum(v['tries']==1 and v['reason']=='accepted' for v in x),
            accepted=sum(v['reason']=='accepted' for v in x),falls=sub['metrics']['byte_returns'],
            edits=z['edits'],tries=z['tries'],worse=z['worse']))
        if name in ('Z10','Z11'):
            hard=load('Z09','hold')[1]
            for a,b in zip(hard,x):
                assert a['actions']==b['actions'] and a['passes']==b['passes']
                if name=='Z11' and a['tries']<=1:assert a['sha']==b['sha']
        if ref.startswith('Z') and int(ref[1:])>=5:
            old=load(ref,'hold')[1]
            for v,w in zip(old,x):
                equal=0
                for a,b in zip(v['actions'],w['actions']):
                    if a!=b:break
                    equal+=1
                overlaps.append(dict(arm=name,reference=ref,name=w['name'],same_actions=v['actions']==w['actions'],
                        common_prefix=equal,same_packet=v['sha']==w['sha'],tries=w['tries'],previous_tries=v['tries'],
                        change_roi_sse=w['sse']-v['sse']))
        print(name,'gain {gain:+.3f}, vs rule {gain_vs_rule:+.3f} [{lo_rule:+.3f},{hi_rule:+.3f}], {other56:+.3f} remaining, {ms:.0f}ms'.format(**results[-1]))
    save_csv(ROOT/'z_delivery.csv',results)
    save_csv(ROOT/'z_contrasts.csv',contrasts)
    save_csv(ROOT/'z_action_overlap.csv',overlaps)
    time=read(ROOT/'runs/Z17/latency.json')
    assert time['inputs_sha']==digest(ROOT/'zfits/16.pt')
    assert time['weights_sha']==digest(ROOT/'zfits/hard/student.pt')
    assert time['actions'][:16]==time['actions'][16:]==[v['choice'] for v in read(ROOT/'zfits/hard/fixed.json')[:16]]
    assert time['parameters']==8498 and len(time['wall_ms'])==time['n']==150
    print('head only', time['wall_median_ms'], 'ms, p90', time['wall_p90_ms'])
if __name__=='__main__':run()

