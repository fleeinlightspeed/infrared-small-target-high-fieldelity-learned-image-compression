"""Offline checks of the public SGA component and the added zero-centered byte-counting test."""
from analyze import *
from extra import read
import struct,zipfile

def inspect(path,rec):
    b=path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==rec.get('packet_sha256',rec.get('sha'))
    sig,h,w,r,c,side,z=struct.unpack_from('>4s6I',b)
    assert sig==b'BXA1' and side==0 and len(b)==int(rec['bytes'])
    assert (h,w)==(64*r,64*c)
    assert z==int(rec.get('z',rec.get('z_bytes')))
    assert len(b)-z-28==int(rec.get('y',rec.get('y_bytes')))
    return w*h

def generate(stems):
    path=run/'Author'
    rows=[]
    for key in stems:
        stem=key+'_2000'
        with zipfile.ZipFile(path/(stem+'.npz'))as f:
            assert set(f.namelist())=={'y0.npy','z0.npy','y.npy','z.npy'}and f.testzip()is None
        data=json.loads((path/(stem+'.json')).read_text())
        assert data['steps']==data['trajectory'][-1]['step']==2000
        origin,edited=read(path/(stem+'_audit.csv'))
        baseline=inspect(path/(stem+'_init.bin'),origin)
        assert baseline==inspect(path/(stem+'_edited.bin'),edited)
        for label,r in [('init',origin),('edited',edited)]:
            source=data['init'] if label=='init' else data['trajectory'][-1]
            assert abs(float(r['actual_bpp'])-int(r['bytes'])*8/baseline)<1.e-9
            assert abs(float(r['orig_estimate'])-source['bpp_likelihood'])<1.e-6
            assert abs(float(r['rgb_psnr'])-source['psnr'])<1.e-4
        methods=read(path/'aux'/(stem+'.csv'))
        assert len(methods)==4 and len({a['variant']for a in methods})==4
        best=min(methods,key=lambda a:int(a['bytes']))
        assert [a for a in methods if int(a['selected'])]==[best]
        for a in methods:
            assert inspect(path/'aux'/a['file'],a)==baseline
            assert float(a['max_image_difference'])==0 and a['rgb_psnr']==edited['rgb_psnr']
        q=dict(name=key,init_rgb=float(origin['rgb_psnr']),edited_rgb=float(edited['rgb_psnr']),
               init_est=float(origin['orig_estimate']),last_est=float(edited['orig_estimate']),
               initial_bpp=float(origin['actual_bpp']),edited_bpp=float(edited['actual_bpp']),
               initial_bytes=int(origin['bytes']),edited_bytes=int(edited['bytes']),edited_z=int(edited['z_bytes']),
               best=best['variant'],best_bytes=int(best['bytes']),best_bpp=float(best['bpp']),best_z=int(best['z']),
               max_abs_diff=0.,suspicious_symbols=int(edited['spikes_gt_10_bits']),total_z=int(edited['z_symbols']))
        print(key,q['initial_bytes'],q['edited_bytes'],q['best_bytes'],q['best'],'0 pixel changes')
        rows.append(q)
    d=root/'tables/author';d.mkdir(parents=True,exist_ok=True)
    output(d/'audit.csv',rows)
    (d/'audit.json').write_text(json.dumps(rows,indent=1))
if __name__=='__main__':generate(sys.argv[1:]or['001114','kodim01'])
