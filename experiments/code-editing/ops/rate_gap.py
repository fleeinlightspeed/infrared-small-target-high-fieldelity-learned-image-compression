"""Decompose estimated and measured changes at the chosen last step. No new selection."""
from analyze import *
from extra import read

def build(table):
    folder=root/'tables'/table
    stat=json.loads((folder/'stats.json').read_text())
    per=[];groups=[]
    by_tag={}
    for row in read(folder/'candidates.csv'):
        if row['raw']=='1' and row['est_base']!='':
            by_tag.setdefault(row['tag'],[]).append(row)
    for tag,rows in by_tag.items():
        assert [a['name'] for a in rows]==stat['names']
        methods={r['label']:r for r in stat['rows']}
        base=methods[stat['rows'][0]['label']]
        raw=methods[tag+'_raw']
        out=[]
        for row in rows:
            signal=int(row['step_info'])
            pred=(float(row['est_y'])+float(row['est_z'])-float(row['est_base']))/8+signal
            real=int(row['delta_bytes'])
            out.append(dict(tag=tag,name=row['name'],change_est_bytes=pred,change_bytes=real,
                discrepancy=real-pred,header_step=signal,dy=float(row['dy']),dz=float(row['dz']),
                growth_despite_estimate=int(real>0 and pred<=0),estimated_saving=int(pred<=0),
                raw_smaller_without_header=int(real>0 and real<=signal),full_factor=float(row['full_ratio']),
                weighted_factor=float(row['pred_ratio'])))
        a=v(out,'change_est_bytes');b=v(out,'change_bytes');d=b-a
        assert b.sum()==raw['bytes']-base['bytes']
        corr=float(np.corrcoef(a,b)[0,1]) if min(a.std(),b.std())>0 else None
        groups.append(dict(tag=tag,n=len(rows),est_delta_pct=a.sum()*100/base['bytes'],
            actual_delta_pct=b.sum()*100/base['bytes'],est_B_mean=a.mean(),actual_B_mean=b.mean(),
            gap_median=float(np.median(d)),abs_gap_mean=np.abs(d).mean(),abs_gap_p95=float(np.percentile(abs(d),95)),
            r=corr,est_saving=int((a<=0).sum()),real_saving=int((b<=0).sum()),
            missed_overflow=int(v(out,'growth_despite_estimate').sum()),
            plus_header_only=int(v(out,'raw_smaller_without_header').sum()),
            full_factor_median=float(np.median(v(out,'full_factor'))),
            pred_factor_median=float(np.median(v(out,'weighted_factor')))))
        per.extend(out)
    if not groups:
        print(table,'no SGA rate estimates for this study')
        return
    output(folder/'rate_gap.csv',groups)
    output(folder/'rate_gap_by_image.csv',per)
    (folder/'rate_gap.json').write_text(json.dumps(groups,allow_nan=False,indent=1))
    print(table,'actual vs estimate:',len(per),'outcomes')

if __name__=='__main__':
    for tbl in sys.argv[1:]:build(tbl)
