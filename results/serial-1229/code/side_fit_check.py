"""Verify the four original FTIC-A training inputs and products, offline."""
from report import ROOT,read,save_csv
from check_legacy import hashfile
import sys
def run(n):
    ref=ROOT/'assets/saturday/original'
    out=[]
    for i,sub in enumerate(('filter','block_fit','fold_fit','calibration'),9):
        if i>n:break
        arm=f'SA{i:02d}'
        cur=ROOT/'runs'/arm;old=ref/sub
        assert int((cur/'status').read_text())==0
        if i==9:
            controls=['settings.json','inputs.json','model.json','epoch_100.pt']
            stats=read(cur/'history.json');base=read(old/'history.json')
            assert len(stats)==len(base)==100
            norm=lambda t:{k:v for k,v in t.items() if k!='seconds'}
            matched=sum(norm(x)==norm(y) for x,y in zip(stats,base))
            assert {s['epoch'] for s in stats}==set(range(1,101))
            assert read(cur/'model.json')['sha']==hashfile(cur/'epoch_100.pt')
            assert len(read(cur/'inputs.json'))==663
            param=f"{read(cur/'model.json')['parameters']} parameters / {matched} of 100 training entries"
            count=663
        else:
            controls=['fit.json']
            data=read(cur/'fit.json')
            if i==10:
                param=f"limit {data['limit']} from {len(data['limits'])}"
                count=data['n']
            elif i==11:
                profile=data['profile']
                param=f"bits {profile['bits']}, step {profile['step']}, texture {profile['texture']}, fit {data['fit']}, valid {data['valid']}"
                count=data['fit']+data['valid']
            else:
                param=f"width {data['width']} from {len(data['widths'])}, delta {data['delta']} bytes"
                count=data['n']
        for name in controls:
            src,dst=old/name,cur/name
            assert dst.read_bytes()==src.read_bytes()
            out.append(dict(arm=arm,family=sub,train=count,name=name,sha256=hashfile(dst),summary=param))
        print(arm,'verified',len(controls),'files',count,'inputs',param)
    save_csv(ROOT/'side_fit.csv',out)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 12)

