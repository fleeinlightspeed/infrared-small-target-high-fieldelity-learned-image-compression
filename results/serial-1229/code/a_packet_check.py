"""Independently split 256 x 256 FTIC-A packet trailers and reprice at the per-file limit."""
from report import ROOT,save_csv
from pathlib import Path
from hashlib import sha256
import csv,math,struct,sys
def rows(src):
    with src.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def audit(complete=True):
    headers={'A':'FLX1','Blind':'FLX1','Slim':'FLX1','One':'FR11','Three':'FR31','Guided':'FR31',
        'Aligned':'FR31','AlignedNet':'FR31','Block':'FB21','BudgetBlock':'FB21',
        'Center':'FM24','Fold':'FM24','BudgetCenter':'FM24','BudgetFold':'FM24',
        'Aone_Sharp':'FLX1','Aone_Feed':'FLX1','Aone_Unit':'FLX1','A5_gao':'CEL1'}
    fixed={'Blind':'A','Guided':'Three','Fold':'Center','AlignedNet':'Aligned','BudgetFold':'BudgetCenter'}
    archive={r['method']:r for r in rows(ROOT/'a_gate.csv')}
    assert set(headers)==set(archive)
    trials={}
    for p in sorted((ROOT/'runs').glob('SA*/status')):
        if int(p.read_text()):continue
        for file,key in [('side.csv','label'),('labels.csv','method')]:
            f=p.parent/file
            if not f.is_file():continue
            rs=rows(f);tag=rs[0][key]
            if tag not in headers:continue
            assert tag not in trials and len(rs)==len(set(r['name'] for r in rs))==664
            assert all(r[key]==tag for r in rs)
            trials[tag]=(p.parent,rs)
    if complete:assert set(trials)==set(headers)
    def load(t,i):
        path,records=trials[t]
        b=(path/'packets'/('%04d.pkt'%i)).read_bytes()
        r=records[i]
        assert int(r['bytes'])==len(b) and r['sha']==sha256(b).hexdigest()
        return r,b
    base=trials['A'][1]
    table=[]
    for tag,(path,records) in trials.items():
        case=archive[tag]
        magic=headers[tag].encode('ascii')
        sse_orig=sse_new=sse_capped=0.
        all_bytes=capped=n_larger=n_same=aux=components=saved=0
        for i,r in enumerate(records):
            a=base[i]
            assert r['name']==a['name']
            _,b=load(tag,i)
            assert b[:4]==magic
            if 'primary' in r:
                ref='Slim' if tag.startswith('Budget') or tag.startswith('Aligned') or tag=='Slim' else 'A'
                pri,raw=load(ref,i)
                assert pri['name']==a['name'] and int(r['primary'])==len(raw) and raw[:4]==b'FLX1'
                assert b[4:len(raw)]==raw[4:] and struct.unpack_from('>2I',raw,4)==(256,256)
                n=len(b)-len(raw)
                if magic==b'FLX1':assert n==0
                else:
                    assert n==1+(3 if magic==b'FR11' else 5)*b[-1]
                    components+=b[-1]
                if tag in fixed:assert load(fixed[tag],i)[1]==b
                saved+=int(a['bytes'])-len(raw);aux+=n
                err=float(r['target_sse'])
            else:
                assert r['match']=='True' and r['old_sha']==r['sha'] and int(r['old_bytes'])==len(b)
                assert a['sha']==r['base_sha'] and int(a['bytes'])==int(r['base_bytes'])
                err=float(r['sse'])
            size=int(a['bytes']);old=float(a['target_sse'])
            sse_orig+=old;sse_new+=err;sse_capped+=old if len(b)>size else err
            all_bytes+=len(b);n_larger+=int(len(b)>size);n_same+=int(r['sha']==a['sha']);capped+=min(size,len(b))
        raw_dB=10*math.log10(sse_orig/sse_new);gate_dB=10*math.log10(sse_orig/sse_capped)
        assert abs(raw_dB-float(case['raw']))<1e-10 and abs(gate_dB-float(case['gain']))<1e-10,(tag,case,raw_dB,gate_dB)
        assert int(case['raw_total'])==all_bytes and int(case['total'])==capped and int(case['over'])==n_larger
        side='primary' in records[0]
        if side:assert 570583-saved+aux==all_bytes
        table.append(dict(arm=path.name,method=tag,files=len(records),magic=magic.decode(),same_as_A=n_same,
             payload_identical_to=fixed.get(tag,''),base_savings=saved if side else '',added=aux if side else '',
             component_records=components if side else '',all_bytes=all_bytes,raw=raw_dB,over=n_larger,
             gate_bytes=capped,gate=gate_dB))
    if complete:
        save_csv(ROOT/'a_packet_check.csv',table)
        # Check that a decoder difference is never confounded by different byte gates.
        parts=[]
        corrected=['Aligned','AlignedNet','BudgetBlock','BudgetCenter','BudgetFold']
        for i,a in enumerate(base):
            from_slim=trials['Slim'][1][i]
            sizes={int(trials[t][1][i]['bytes']) for t in corrected}
            assert len(sizes)==1
            n=sizes.pop()
            b=int(a['bytes']);p=int(from_slim['bytes']);side=n-p
            assert side==int(trials['Block'][1][i]['bytes'])-b
            s=trials['BudgetBlock'][1][i]
            gain=float(a['target_sse'])-float(s['target_sse'])
            parts.append(dict(name=a['name'],base_bytes=b,slim_bytes=p,primary_savings=b-p,
                              side_bytes=side,candidate_bytes=n,shortfall=max(n-b,0),unused=max(b-n,0),
                              permitted=int(n<=b),budget_block_saved_sse=gain,
                              kept_saved_sse=gain if n<=b else 0.))
        assert sum(v['shortfall']-v['unused'] for v in parts)==221
        assert sum(v['permitted'] for v in parts)==249
        print('per-image budgets:',{k:sum(v[k] for v in parts) for k in ('primary_savings','side_bytes','shortfall','unused','permitted','budget_block_saved_sse','kept_saved_sse')})
        save_csv(ROOT/'a_budget_detail.csv',parts)
    print(len(trials),'matched A settings',sum(t['files'] for t in table),'streams, identical pairs',sum(t['files'] for t in table if t['payload_identical_to']))
if __name__=='__main__':audit('--partial' not in sys.argv)

