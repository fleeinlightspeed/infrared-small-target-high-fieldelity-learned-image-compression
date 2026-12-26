"""Reconstruct a stored L-family result without the input, labels or detector.

The default first checks compatibility before decoding an archived entropy stream.
On a different backend, the original integer indices can be packed afresh. This
does not count the index sidecar as a deployable compressed file.
"""
from pack import *
import argparse,re

def get_values(run,tag,name,item):
    s=name[:-4];p=run/'indices'
    record=json.loads((p/(s+'.json')).read_text())
    assert record['name']==name
    if item['sha'] in (record['base'],record['Z']):
        file=p/(s+'.npz')
        assert sha(file.read_bytes())==record['sha']
        key='q' if item['sha']==record['base'] else 'Z'
        with np.load(file,allow_pickle=False)as index:
            q,z=[torch.from_numpy(index[k]).to(DEVICE).float().unsqueeze(0)for k in (key,'z')]
        return q,z,1.,0
    return read_npz(run/tag/(Path(item['stream']).stem+'.npz'))

@torch.no_grad()
def replay(folder,table,tag,name,kind,output,mode):
    assert re.fullmatch(r'[A-Za-z0-9_]+',tag) and re.fullmatch(r'[A-Za-z0-9_]+',table)
    if not name.endswith('.png'):name=name+'.png'
    assert re.fullmatch(r'[0-9]{6}\.png',name)
    folder=Path(folder).resolve()
    run=folder/'runs'
    paid=folder/'tables'/table/'evaluated'/tag/'chosen.json'
    choices=json.loads(paid.read_text())
    item=choices[name][kind]
    assert Path(item['stream']).name==item['stream']
    packet=(run/tag/'packets'/item['stream']).read_bytes()
    assert sha(packet)==item['sha'] and len(packet)==item['size']
    assert packet[:4]in (b'FLX1',b'CEL1'),'This reader is for L-family packets.'
    q,z,dy,i=get_values(run,tag,name,item)
    assert dy==item['dy'] and i==item['zidx']
    model=Model('L');cd=Coder(model)
    local=cd.encode(q,z,dy,i,explicit=packet[:4]==b'CEL1')
    same=(packet==local)
    if not same and mode=='original':
        raise RuntimeError('Local entropy coding differs from this record. Use the original GPU stack or --mode portable.')
    # The archived stream is only fed to the arithmetic decoder when reproduced byte for byte.
    use=packet if same else local
    q2,z2,decoded,dy2,i2=cd.decode(use)
    assert q2.equal(q) and z2.equal(z) and dy==dy2 and i==i2
    recon=model.run(q,z,dy,2**(.5*i))[0]
    assert float((recon-decoded).abs().max())<2e-4
    path=Path(output)
    path.mkdir(exist_ok=True,parents=True)
    prefix=path/(name[:-4]+'_'+tag+'_'+kind)
    frame=prefix.with_suffix('.bin')
    assert not any(prefix.with_suffix(ext).exists()for ext in ('.bin','.png','.json','.npy')),'Use an empty output path.'
    frame.write_bytes(use)
    y=luma(decoded)[0,0].cpu().numpy()
    np.save(prefix.with_suffix('.npy'),y,allow_pickle=False)
    Image.fromarray(np.rint(y).clip(0,255).astype(np.uint8)).save(prefix.with_suffix('.png'))
    info=dict(input_name=name,tag=tag,kind=kind,table=table,device=DEVICE,same_packet=same,
        source='archived verified stream' if same else 'locally repacked saved indices',
        recorded_bytes=len(packet),recorded_sha=sha(packet),local_bytes=len(use),local_sha=sha(use),
        main_symbols=int(q.numel()),hyper_symbols=int(z.numel()),main_step=dy,hyper_index=i)
    prefix.with_suffix('.json').write_text(json.dumps(info,indent=1))
    print(info['source'],name,tag,kind,'recorded/local',len(packet),len(use),'checked all symbols')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',default=str(HERE))
    p.add_argument('--table',default='main664')
    p.add_argument('--tag',default='Zlocal')
    p.add_argument('--name',default='001114.png')
    p.add_argument('--kind',choices=['raw','cap','base','dz1'],default='raw')
    p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['original','portable'],default='portable')
    replay(**vars(p.parse_args()))
