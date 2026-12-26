"""Single image command line. No dataset, annotation or precomputed instruction is needed."""
from fast_codec import *
from codec_env import current,confirm
import argparse

def record(path,data):
    path.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
def image(path):
    with Image.open(path)as im:
        if im.mode not in ('L','RGB')or im.size not in ALLOWED:raise ValueError('Use an 8-bit gray or RGB square of size 256 or 512')
        return np.array(im.convert('RGB'))
def check_out(out,targets):
    for name in targets:
        if name.exists():raise FileExistsError(str(name))
    out.parent.mkdir(parents=True,exist_ok=True)
def execute():
    parser=argparse.ArgumentParser(description='FTIC-A target compression. Use trusted files with matching arithmetic environments.')
    sub=parser.add_subparsers(dest='op',required=True)
    a=sub.add_parser('encode')
    a.add_argument('image',type=Path);a.add_argument('packet',type=Path)
    a.add_argument('--method',choices=ROUTES,default='Three')
    a.add_argument('--detector',choices=['cpu',DEVICE] if DEVICE!='cpu'else ['cpu'],default=DEVICE)
    b=sub.add_parser('decode')
    b.add_argument('packet',type=Path);b.add_argument('out',type=Path)
    b.add_argument('--post',choices=['yes','no','auto'],default='auto',help='Optional postfilter. auto uses the encoding log and otherwise defaults to no.')
    b.add_argument('--npy',action='store_true',help='Also save unclipped-precision floating luma after clamping.')
    for s in (a,b):s.add_argument('--no-log',action='store_true')
    args=parser.parse_args()
    pkt=args.packet
    log=pkt.with_name(pkt.name+'.json')
    if args.op=='encode':
        check_out(pkt,[pkt,log])
        rgb=image(args.image)
        codec=Fast([args.method],detector=args.detector)
        tick=now()
        blob,c=codec.packet(rgb,args.method)
        elapsed=now()-tick
        if blob[:4]==BASE:raw_size=len(blob)
        elif blob[:4]==fold.MAGIC:raw_size=len(fold.parts_fold(blob)[0])
        else:raw_size=len((separate if blob[:4]==MAGIC else unwrap)(blob)[0])
        count=int(c.sum()) if c is not None else None
        note=dict(route=args.method,post=args.method in POST,method_id=blob[:4].decode('ascii'),env=current(),sha=sha(blob),size=len(blob),
                  bpp=8*len(blob)/np.prod(rgb.shape[:2]),extra=len(blob)-raw_size,predicted=count,seconds=elapsed,
                  detector=args.detector if c is not None else None,width=codec.width)
        pkt.write_bytes(blob)
        if not args.no_log:record(log,note)
    else:
        out=args.out
        if out.suffix.lower()!='.png':raise ValueError('save the decoded image as .png')
        other=out.with_suffix('.npy')
        audit=out.with_name(out.name+'.json')
        check_out(out,[out]+([other]if args.npy else [])+([]if args.no_log else [audit]))
        if not 28<=pkt.stat().st_size<=16777216:raise ValueError('unexpected packet length')
        blob=pkt.read_bytes()
        post=args.post=='yes'
        if log.exists():
            meta=json.loads(log.read_text())
            if meta['sha']!=sha(blob):raise ValueError('the packet does not match its log')
            confirm(meta['env'])
            if args.post=='auto':post=bool(meta['post'])
        codec=Fast(['Blind' if post else 'A'],decode_only=True)
        tick=now()
        gray=codec.receive(blob,post)
        elapsed=now()-tick
        if not np.isfinite(gray).all():raise ValueError('non-finite reconstruction')
        if args.npy:np.save(other,gray,allow_pickle=False)
        Image.fromarray(np.clip(np.rint(gray),0,255).astype('uint8')).save(out)
        note=dict(sha=sha(blob),luma_sha=sha(gray.tobytes()),size=len(blob),post=post,env=current(),seconds=elapsed)
        if not args.no_log:record(audit,note)
    print(json.dumps(note,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':execute()
