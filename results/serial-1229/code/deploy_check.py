"""One packaged encoder at a time. Test on fixed development IDs using archived detector masks."""
import argparse,json,sys,zipfile,zlib,os
from pathlib import Path
import deploy,base,runtime,pack
from deploy import open_encoder
import torch
from base import Model,sha
from pack import Coder
from search import luma
from codec_env import current
def main():
    p=argparse.ArgumentParser()
    p.add_argument('arm')
    a=p.parse_args()
    rows=json.loads((Path(os.environ['N'])/'runs'/a.arm/'hold/rows.json').read_text())
    rows=[r for r in rows if r['method']==a.arm]
    assert len(rows)==64
    pkg=(Path(os.environ["N"])/"encoder"/"src").resolve()
    assert all(Path(m.__file__).resolve().parent==pkg for m in (deploy,runtime,base,pack))
    encoder=open_encoder(a.arm)
    decoder=Coder(Model('L'))
    results=[]
    from base import Images
    db=Images.__new__(Images)
    db.zip=zipfile.ZipFile('inputs/correction/train.zip')
    db.cores=json.loads(zlib.decompress(Path('inputs/correction/train_predictions.z').read_bytes()))
    with torch.no_grad():
        for ix in (0,1,2,31,63):
            r=rows[ix];name=r['name']
            x,c,b=db.read([name])
            core=c[0,0].cpu().numpy().astype('uint8')
            frame,info=encoder.compress(db.zip.read(name),core)
            assert sha(frame)==r['sha'] and len(frame)<=info['baseline_bytes']
            assert info['reconstructions']==0 and not hasattr(encoder.model.net,'g_s')
            q,z,rec,dy,idx=decoder.decode(frame)
            assert decoder.encode(q,z,dy,idx,explicit=False)==frame
            y=luma(rec)[0].contiguous().cpu().numpy()
            assert sha(y.tobytes())==r['luma_sha']
            results.append(dict(index=ix,sha=r['sha'],recon=0,bytes=len(frame),baseline=info['baseline_bytes'],luma=r['luma_sha']))
    (Path(os.environ['O'])/'verified_delivery.json').write_text(json.dumps(dict(arm=a.arm,results=results,system=current(),code_dir_checked=True),indent=1))
    print(a.arm,'validated',len(results),'independent files, reconstructions 0')
if __name__=='__main__':main()

