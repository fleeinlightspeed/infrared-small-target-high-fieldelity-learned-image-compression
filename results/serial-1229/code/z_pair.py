from report import ROOT,load,aligned,read
import sys
def run(name):
    assert name in ['Z10','Z11']
    l,x=load('Z09','hold')
    m,y=load(name,'hold')
    aligned(l,m,True)
    a,b=[read(ROOT/'runs'/k/'external.json') for k in ['Z09',name]]
    assert {k for k in a if a[k]!=b[k]}==({'path_only'} if name=='Z10' else {'tries'})
    for p,q in zip(x,y):
        assert all(p[f]==q[f] for f in ('actions','passes','joint_calls','proxy_calls','no_ops','repeat_moves'))
        if name=='Z11':
            assert q['trial_sizes']==p['trial_sizes'][:1]
            if p['tries']<=1:assert p['sha']==q['sha']
            else:assert q['reason']=='bytes'
        if name=='Z10' and q['reason']=='accepted':assert q['on_path']
    print('same 64 paths, first try exceeded',sum(v['tries']>1 for v in x),
          'unchanged',sum(a['sha']==b['sha'] for a,b in zip(x,y)))
if __name__=='__main__':run(sys.argv[1])

