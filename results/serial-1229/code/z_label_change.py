"""What is learned on the kept states, including Z's stall decisions?"""
from report import ROOT,save_csv
from z_align_eval import data_for
def main():
    rows=[]
    for training in [True,False]:
        kept,refs=data_for(ROOT.parent/'z-pilot/result',ROOT.parent/'z-align/values',training)
        for name,fold,t,r,delta,truth,before,idx in refs:
            old=r['last']-float(r['zval'][r['choice'],0]) if r['choice']>=0 else 0.
            now=r['last']-float(truth[idx-1,0]) if idx else 0.
            if before>=0:assert now>=old-1e-4
            rows.append(dict(name=name,fold=fold,step=t+1,old=before,new=idx,covered=before>=0,
                  reclassified=before!=idx,student_improves=now>old+1e-4,teacher_gain=old,best_144_gain=now))
        q=[a for a in rows if a['fold']==fold]
        print(fold,'mapped',sum(a['covered'] for a in q),'of',len(q),'changed within mapped',sum(a['reclassified'] and a['covered'] for a in q),
              'stall',sum(a['old']==0 for a in q),sum(a['new']==0 for a in q),'improved',sum(a['student_improves'] for a in q))
    save_csv(ROOT/'z_label_changes.csv',rows)
if __name__=='__main__':main()

