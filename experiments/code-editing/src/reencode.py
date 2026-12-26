"""Cross-platform control. Identical saved hard indices, fresh same-device encode/decode."""
from pack import *
from score import rows_csv
import argparse
def parts(data):
    name,h,w,zh,zw,side,z=struct.unpack_from('>4s6I',data)
    assert (name,h,w,zh,zw)==(b'FLX1',256,256,4,4)
    return data[:28],data[28:28+side],data[28+side:28+side+z],data[28+side+z:]

@torch.no_grad()
def compare(root,n):
    assert DEVICE=='cpu'
    run=Path(root).resolve()/'runs'
    model=Model('L');cd=Coder(model)
    out=HERE/'checks/reencode'
    out.mkdir(parents=True,exist_ok=True)
    names=(HERE/'inputs/test.txt').read_text().splitlines()[:n]
    rows=[]
    for name in names:
        stem=name[:-4]
        ref=json.loads((run/'indices'/(stem+'.json')).read_text())
        path=run/'indices'/(stem+'.npz')
        assert ref['sha']==sha(path.read_bytes())
        with np.load(path,allow_pickle=False) as f:
            arrays={k:torch.from_numpy(f[k]).float().unsqueeze(0) for k in ['q','Z','z']}
        for group,pk,key in [('base','_base.bin','q'),('Z','_Z.bin','Z')]:
            packet=(run/'Zlocal/packets'/(stem+pk)).read_bytes()
            assert sha(packet)==ref[group]
            new,_=cd.checked(arrays[key],arrays['z'])
            (out/(stem+pk)).write_bytes(new)
            equal=[int(a==b)for a,b in zip(parts(packet),parts(new))]
            rows.append(dict(name=name,group=group,bytes_gpu=len(packet),bytes_cpu=len(new),
                same_frame=int(new==packet),same_header=equal[0],same_side=equal[1],
                same_z=equal[2],same_y=equal[3],sha_gpu=sha(packet),sha_cpu=sha(new)))
            print(name,group,len(packet),len(new),equal,flush=True)
    rows_csv(out/'compare.csv',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--n',type=int,default=2)
    compare(**vars(p.parse_args()))
