import sys,torch,re,yaml
from types import SimpleNamespace
from inspectw import read
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
def load(k):
    ck=read(k)
    if k=='song':
        sys.path.insert(0,'src/song')
        from models.models import SpatiallyAdaptiveCompression
        model=SpatiallyAdaptiveCompression(N=192,M=192,sft_ks=3,prior_nc=64)
        sd=ck['model']
    else:
        sd={name.removeprefix('module.'):v for name,v in ck['state_dict'].items()}
        for key in list(sd):
            match=re.fullmatch(r'entropy_bottleneck._(matrix|bias|factor)(\d+)',key)
            if match:
                group={'matrix':'matrices','factor':'factors','bias':'biases'}[match[1]]
                sd['entropy_bottleneck.'+group+'.'+match[2]]=sd.pop(key)
        n,m=sd['g_a0.weight'].shape[0],sd['g_a6.weight'].shape[0]
        print('width',n,m)
        if k=='kao':
            from ported.kao import TIC_PromptModel
            cfg=SimpleNamespace(**yaml.safe_load(open('src/kao/config/eval.yaml')))
            model=TIC_PromptModel(n,m,prompt_config=cfg)
        else:
            from ported.jin import TIC
            model=TIC(n,m)
    model.load_state_dict(sd,strict=True)
    model.eval()
    model.update(force=True)
    print(k,'strict loaded',sum(p.numel() for p in model.parameters()))
    return model.to("cuda" if torch.cuda.is_available() else "cpu")
if __name__=='__main__':
    import traceback
    for k in sys.argv[1:]:
        try:load(k)
        except Exception:traceback.print_exc(limit=4)
