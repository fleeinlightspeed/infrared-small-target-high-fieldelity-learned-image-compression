"""Lightweight post-transfer checks. No model invocation on a different device."""
import argparse,zipfile,hashlib
from packets import parts
from analyze import run,root,json
def verify(start,n,tags):
    sample=(root/'inputs/test.txt').read_text().splitlines()[start:start+n]
    counts={'packets':0,'arrays':0}
    for name in sample:
        stem=name[:-4];arch_hash={}
        for tag in tags:
            path=run/tag;pk=path/'packets'
            dirs=sorted(pk.glob(stem+'_z*.json'));assert dirs
            for f in dirs:
                meta=json.loads(f.read_text());cfg=meta['config']
                assert cfg['split']=='test' and cfg['tag']==tag and meta['name']==name
                assert len(dirs)==len(cfg.get('grid','0').split(','))
                a=cfg['arch'];orig=meta['base']
                assert arch_hash.setdefault(a,orig['sha'])==orig['sha']
                parts(pk/(stem+'_base.bin'),dict(orig,zidx=0,dy=1.))
                assert meta['trial'][-1]['step']==cfg['steps']
                if cfg['method']=='selection':
                    note=meta['trace']
                    best=min(note['options'],key=lambda k:(k['score'],k['size']))
                    assert best['tag']==note['source'] and best['sha']==meta['trial'][0]['sha']
                    assert note['tries']<=24
                elif cfg['method']!='Z':
                    record=json.loads((path/f.name).read_text())
                    assert record['name']==name and record['config']==cfg
                    assert record['device']=='cuda' and record['deterministic']
                for r in meta['trial']:
                    parts(pk/r['stream'],r);counts['packets']+=1
                    if cfg['method'] not in ('Z','selection') or (cfg['method']=='selection' and note['source']==cfg['options'][1]):
                        p=path/(r['stream'][:-4]+'.npz')
                        with zipfile.ZipFile(p)as z:
                            assert set(z.namelist())=={'q.npy','r.npy','idx.npy','dy.npy'} and z.testzip()is None
                        counts['arrays']+=1
    print('post-transfer',sample[0],sample[-1],len(sample),tags,counts)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('start',type=int);p.add_argument('n',type=int);p.add_argument('tags',nargs='+')
    verify(**vars(p.parse_args()))
