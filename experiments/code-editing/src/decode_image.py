"""Decode trusted 256x256 or 512x512 files without original, ROI or latent archive."""
import argparse,json,os,struct
from pathlib import Path
os.environ.setdefault('CE_STRICT','1')
from pack import Model,Coder,DEVICE,sha,luma,torch,Image,np,DS

import codec_env

@torch.no_grad()
def decode(files,output,summary=None):
    expected={}
    if summary:
        manifest=json.loads(summary.read_text())
        codec_env.confirm(manifest['environment'])
        expected={r['sha']:r['sha_luma']for r in manifest['files']}
    if not files or len({p.stem for p in files})!=len(files):
        raise ValueError('Use inputs with unique filename stems.')
    output.mkdir(exist_ok=False,parents=True)
    coders={}
    results=[]
    for f in files:
        frame=f.read_bytes()
        if summary and sha(frame)not in expected:raise ValueError('Packet not in the encoding manifest')
        arch={b'CEL1':'L',b'FLX1':'L',b'BHP1':'B',b'CEB1':'B'}.get(frame[:4])
        if not arch:raise ValueError(f'Unrecognized packet {f.name}')
        off=4+(DS.size if frame[:2]==b'CE'else 0)
        if len(frame)<off+24:raise ValueError('Incomplete packet header')
        h,w,a,b=struct.unpack_from('>4I',frame,off)
        if (h,w,a,b)==(256,256,4,4):factory=Coder
        elif arch=='L'and (h,w,a,b)==(512,512,8,8):
            from native import NativeCoder
            factory=NativeCoder
        else:raise ValueError('Unsupported packet dimensions')
        key=(arch,h,w)
        if key not in coders:coders[key]=factory(Model(arch))
        cd=coders[key]
        q,z,im,dy,idx=cd.decode(frame)
        recreated=cd.encode(q,z,dy,idx,explicit=frame[:2]==b'CE')
        if recreated!=frame:
            raise ArithmeticError(f'Could not reproduce {f.name}. Verify the model and original entropy-coding environment.')
        y=luma(im)[0,0].cpu().numpy()
        if y.shape!=(h,w)or not np.isfinite(y).all():raise ArithmeticError('Invalid decoded pixels')
        if summary and sha(y.astype('<f4').tobytes())!=expected[sha(frame)]:
            raise ArithmeticError('Decoded samples do not match the original output')
        np.save(output/(f.stem+'.npy'),y,allow_pickle=False)
        Image.fromarray(np.rint(y).clip(0,255).astype('uint8')).save(output/(f.stem+'.png'))
        results.append(dict(name=f.name,backbone=arch,device=DEVICE,sha=sha(frame),bytes=len(frame),
            bpp=len(frame)*8/(h*w),height=h,width=w,dy=dy,zidx=idx,sha_luma=sha(y.astype('<f4').tobytes())))
        print('verified',f.name,arch,len(frame),'bytes')
    (output/'decoded.json').write_text(json.dumps(dict(environment=codec_env.current(),files=results),indent=2,allow_nan=False))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('files',nargs='+',type=Path)
    a.add_argument('--output',required=True,type=Path)
    a.add_argument('--summary',type=Path,help='Optional original summary.json for runtime and output checks')
    decode(**vars(a.parse_args()))
