"""Inspect local CPU wiring results, optional separate GPU checks, write a checksum-tested archive."""
from report import ROOT,read,load,save_csv
from check_legacy import hashfile
import hashlib,zipfile,sys
def run():
    folder=ROOT/'encoder';info=read(ROOT/'encoder_local.json')
    plans=info['plans'];logs=[];deployed=[]
    assert sorted(v["arm"] for v in plans)==sorted("E00 E03 E04 D03 U04 D05 D06 D08 T01 U08 M07 I01 I03 I04 I06 H01 H02 P01 G01 G02 G03 G04 G05 G06".split()) and info['cpu_only'] and info['backbone_loaded']==False
    for v in plans:
        k=v['arm']
        w=read(ROOT/'encoder_wiring'/(k+'.json'))
        assert v['synthetic_actor_cases']==3 and v['synthetic_proxy'] and w['arm']==k
        assert w['device']=='cpu' and not w['real_ftic_l'] and not w['cuda_graph']
        assert len(w['records'])==2
        for item in w['records']:
            assert item['bytes']<=item['L_bytes'] and item['entropy_roundtrip'] and item['encoder_synthesis']==0
            if item['decision']=='bytes':assert item['trial_bytes']>item['L_bytes']
            if item['decision']=='accepted':assert 0<item['edits']==item['trial_edits'] and item['bytes']==item['trial_bytes']
            if item['mask']=='empty':assert item['blocks']==item['edits']==0 and item['decision']=='stop'
            logs.append(dict(arm=k,**item))
        g=ROOT/'runs'/('PK'+k)/'verified_delivery.json'
        if g.exists():
            q=read(g);assert q['code_dir_checked'] and q['arm']==k
            l,rows=load(k,'hold')
            assert [j['index'] for j in q['results']]==[0,1,2,31,63]
            for item in q['results']:
                ref=rows[item['index']]
                assert item['sha']==ref['sha'] and item['bytes']==ref['size'] and item['recon']==0
                assert item['luma']==ref['luma_sha'] and item['baseline']==l[item['index']]['size']
                deployed.append(dict(arm=k,**item))
    assert len(set(r['sha'] for r in logs if r['mask']=='empty'))==1
    save_csv(ROOT/'encoder_wiring/summary.csv',logs)
    if deployed:save_csv(ROOT/'encoder_delivery.csv',deployed)
    print('CPU synthetic checks',len(logs),'trials',sum(x['trial_bytes'] is not None for x in logs),
          'accepted',sum(x['decision']=='accepted' for x in logs),'GPU end to end',len(deployed))
    if '--zip' not in sys.argv:return
    dst=ROOT/'FTIC-L-zero-encoder.zip'
    expected={}
    for row in (folder/'SHA256SUMS').read_text().splitlines():
        h,sub=row.split('  ')
        assert (folder/sub).is_file() and h==hashfile(folder/sub) and '..' not in sub
        expected[sub]=h
    assert len(expected)==info['files']
    expected['SHA256SUMS']=hashfile(folder/'SHA256SUMS')
    with zipfile.ZipFile(dst,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for sub in sorted(expected):z.write(folder/sub,'FTIC-L-zero/'+sub)
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None
        assert len(z.infolist())==len(expected)
        for sub,h in expected.items():assert hashlib.sha256(z.read('FTIC-L-zero/'+sub)).hexdigest()==h
    h=hashfile(dst);(ROOT/(dst.name+'.sha256')).write_text(h+'  '+dst.name+'\n')
    print(dst.name,dst.stat().st_size,h)
if __name__=='__main__':run()
