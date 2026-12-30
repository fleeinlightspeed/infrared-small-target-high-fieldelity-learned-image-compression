"""Separate historical files from matched retraining on the development split."""
from report import ROOT,load,read,aligned,save_csv,compare
from check_legacy import hashfile
import sys

H=ROOT/'assets/roi/historical'
def source_of(tag):
    tab={'bc':('frames-hold','BC'),'mainT2':('pair2_hold','T2'),'mainT4':('rest_hold','T4'),
         'mainT0':('rest_hold','Hard'),'convT2':('simple_hold','Conv')}
    if tag in tab:return tab[tag]
    if tag.startswith('R0'):return ('supplement' if int(tag[1:])<5 else 'hold',tag)
    key=dict(control1='C',state1='S',aoffline='A',mild='M',align1='D',align2='R',guide1='H',guide2='G',stop='P',stopA='AP')[tag]
    return ('holdAP_out' if key=='AP' else 'holdRound_out' if key in ['G','R','P'] else 'holdState_out',key)
def one(folder):
    summary=read(folder/'roi_check.json');ref=list(summary)[-1]
    tag=ref[:3] if ref.startswith('R0') else ref
    d,key=source_of(tag)
    f,=list(H.glob('**/'+d+'/rows.json'))
    old=read(f)
    base=[r for r in old if r['method']=='L'];y=[r for r in old if r['method']==key+'_32']
    assert len(base)==len(y)==64
    x,z=load(folder.name,'hold');aligned(x,base,True)
    assert all(a['size']>=b['size'] for a,b in zip(base,y))
    oldscore=compare(base,y)
    cur=compare(x,z)
    diff=compare(y,z)
    check=summary[ref]
    if check['chosen_same'] and diff['identical']<64:print('CHECK inference match',folder.name,diff['identical'])
    return dict(arm=folder.name,name=tag,archive=key+'_32',reference_epoch=check['reference'],new_epoch=check['selected'],
        exact_selected_weights=check['chosen_same'],old_gain=oldscore['delta'],new_gain=cur['delta'],
        old_over=sum(r['reason']=='bytes' for r in y),new_over=sum(r['reason']=='bytes' for r in z),
        same_decodes=sum(a['luma_sha']==b['luma_sha'] for a,b in zip(y,z)),**diff,
        receipt=hashfile(f))
def run(key):
    rows=[]
    for p in sorted((ROOT/'runs').glob('*/roi_check.json')):
        r=one(p.parent);rows.append(r)
        if key=='all' or r['arm']==key:print('{arm} old {old_gain:+.4f} new {new_gain:+.4f} difference {delta:+.4f} [{lo:+.4f},{hi:+.4f}] identical {identical} over {old_over}/{new_over}'.format(**r))
    save_csv(ROOT/'roi_matched.csv',rows)
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'all')
