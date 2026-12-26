"""Independent detector after all stream choices. Reuse the same decoding evaluator."""
import detect_eval as evaluation
from base import *
import argparse
def independent_net():
    assert sha((HERE/'lib/dnanet/model_DNANet.py').read_bytes())=='1ae0a8130c202d5c1a79a4348563540a15c50bce68e2419520bb058a77980bc2'
    from dnanet.model_DNANet import DNANet,Res_CBAM_block
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64')),type(np.dtype('float32'))]):
        checkpoint=torch_data(HERE/'cache/dna-official.pt','beb41f3e2c7cc3c159e66a2dd5c9c99bfef615f258e5a9b65ace94182b6637e1')
    assert checkpoint['epoch']==1386 and len(checkpoint['state_dict'])==570
    model=DNANet(1,3,Res_CBAM_block,[2]*4,[16,32,64,128,256],deep_supervision=True)
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    assert sum(p.numel()for p in model.parameters())==4696888
    return model.eval().requires_grad_(False)
class Independent(evaluation.Secondary):
    def __init__(self):
        self.det=independent_net().to(DEVICE)
        self.mu=torch.tensor([.485,.456,.406],device=DEVICE)[None,:,None,None]
        self.sigma=torch.tensor([.229,.224,.225],device=DEVICE)[None,:,None,None]
    def input(self,x):
        logits=self.det((x-self.mu)/self.sigma)[-1]
        assert logits.shape==(1,1,256,256)and bool(torch.isfinite(logits).all())
        return (logits[0,0]>0).cpu().numpy()
@torch.no_grad()
def raw(n):
    labels=evaluation.Labels();db=Images();model=Independent()
    sequence=(HERE/'inputs/test.txt').read_text().splitlines()[:n]
    rows=[]
    for j,name in enumerate(sequence):
        x,c,_=db.read([name])
        pred=model.input(x)
        target=labels.get(name)
        rows.append(dict(name=name,tp=int(np.sum(pred&target)),fp=int(np.sum(pred&~target)),
                         fn=int(np.sum(~pred&target)),count=int(np.sum(target)),
                         sha=sha(np.flatnonzero(pred).astype('<i4').tobytes())))
        if (j+1)%50==0:print('DNANet',DEVICE,j+1,'inputs',flush=True)
    assert len(rows)==n
    tot=lambda k:sum(a[k]for a in rows)
    print('DNANet',n,'TP',tot('tp'),'FP',tot('fp'),'FN',tot('fn'),'IoU',100*tot('tp')/(tot('count')+tot('fp')))
    evaluation.rows_csv(HERE/'checks'/f'dna_raw_{DEVICE}_{n}.csv',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('table')
    p.add_argument('--start',type=int,default=0);p.add_argument('--n',type=int,required=True)
    p.add_argument('--job',default='dna_detections')
    opt=p.parse_args()
    if opt.table=='raw':raw(opt.n)
    else:
        assert opt.job.startswith('dna_')
        evaluation.Secondary=Independent
        evaluation.study(**vars(opt))
