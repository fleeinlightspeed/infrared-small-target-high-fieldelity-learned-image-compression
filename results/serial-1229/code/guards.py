"""Characterize failures of proxy support and of a genuine weighted ROI terminal check."""
from report import ROOT,save_csv,read,load
def work():
    samples=[];summary=[]
    for k,s in [('E00','hold'),('O01','hold'),('O05','hold'),('O06','hold'),('O07','hold'),('O10','hold'),('O12','hold'),('E01','test')]:
        if not (ROOT/'runs'/k/s/'verified.json').exists(): continue
        l,r=load(k,s)
        bad=0;disagree=0;weight=0
        for a,b in zip(l,r):
            if b['sse']<=a['sse']:continue
            bad+=1
            p=b['pred_sse']-a['pred_sse']
            g=b.get('guard_delta')
            disagree+=p<0
            weight+=g is not None and g<0
            samples.append(dict(arm=k,split=s,image=a['name'],pixels=a['target'],detected=a['predicted'],
                    true_sse_change=b['sse']-a['sse'],core_change=p,weighted_guard_change=g,
                    measured_guard=b.get('measured_guard'),missed_objects=sum(v['missed'] for v in a['objects']),
                    edits=b['edits'],reason=b['reason']))
        summary.append(dict(arm=k,n=len(l),lost=bad,predicted_core_better=disagree,guard_delta_negative=weight))
        print(k,'bad',bad,'core better',disagree,'guard delta < 0',weight)
    save_csv(ROOT/'guard_detail.csv',samples)
    save_csv(ROOT/'guard_summary.csv',summary)
if __name__=='__main__': work()
