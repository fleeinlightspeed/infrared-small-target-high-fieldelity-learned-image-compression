"""Extra paired comparisons, never selecting per-image winners."""
from report import ROOT,load,aligned,compare,save_csv
import sys,argparse
def run(arm,sources,split):
    base,rows=load(arm,split)
    table=[]
    for source in sources:
        l,x=load(source,split)
        aligned(base,l,True)
        result=compare(x,rows)
        print(arm,'minus',source,'{delta:+.4f} [{lo:+.4f},{hi:+.4f}] LOO [{loo_min:+.4f},{loo_max:+.4f}] W/T/L {win}/{tie}/{loss}, {identical} identical'.format(**result))
        table.append(dict(arm=arm,reference=source,split=split,**result))
    save_csv(ROOT/('extra_'+split+'_'+arm+'_'+'_'.join(sources)+'.csv'),table)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm')
    p.add_argument('sources',nargs='+')
    p.add_argument('--split',default='hold')
    a=p.parse_args()
    run(a.arm,a.sources,a.split)

