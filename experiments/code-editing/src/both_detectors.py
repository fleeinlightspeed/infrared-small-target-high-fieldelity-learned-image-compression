"""Apply two frozen detectors to each decoded packet. Verify against earlier separate passes."""
import base64
from detect_eval import *
from dna_detect import Independent
from review import bounds,as_b64

def fetch(p):return json.loads(p.read_text())

def write_once(path,record):
    if path.exists():assert fetch(path)==record,path.name
    else:save_text(path,record)
def early_record(data,p):
    old=fetch(p)
    assert data['name']==old['name']and list(data['outcomes'])==list(old['outcomes'])
    assert data['outcomes']==old['outcomes'],p.name

@torch.no_grad()
def study_pair(table,start,n,reuse):
    assert torch.are_deterministic_algorithms_enabled()and DEVICE=='cuda'
    assert table in ('main664','paired32','joint664')
    project=table=='joint664'
    assert project or not reuse
    source=HERE/'tables'/table
    info=fetch(source/'stats.json');runs=HERE/'runs'
    names=info['names'][start:start+n]
    assert len(names)==n and names==(HERE/'inputs/test.txt').read_text().splitlines()[start:start+n]
    jobs=[runs/(prefix+('joint_'if project else '')+'detections')for prefix in ('','dna_')]
    for p in jobs:p.mkdir(exist_ok=True)
    a=runs/'originalA';patches=runs/'A_tiles'
    if not project:patches.mkdir(exist_ok=True)
    reference={item['name']:item for item in fetch(a/'manifest.json')['images']}
    choices={};keys={}
    for i,row in enumerate(info['rows']):
        key=row['label']
        if i==0:
            assert key=='L'
            t=info['rows'][1]['label'].rsplit('_',1)[0];kind='base'
        else:t,kind=key.rsplit('_',1)
        if t not in choices:choices[t]=fetch(source/'evaluated'/t/'chosen.json')
        keys[key]=(t,kind)
    labels=Labels();db=Images()
    detectors=(Secondary(),Independent())
    A=original_net();cd=Coder(Model('L'))
    for i,name in enumerate(names):
        file=name[:-4]+'.json'
        entries={'A':(a/'packets',reference[name])}
        for label1,(t,k)in keys.items():entries[label1]=(runs/t/'packets',choices[t][name][k])
        # The first 32 images are also a check of the independent runs.
        if table!='paired32' and all((p/file).is_file()for p in jobs)and(project or (patches/file).is_file()):
            for p in jobs:
                old=fetch(p/file)
                assert old['name']==name and list(old['outcomes'])==['input','input_gray',*entries]
                assert all(old['outcomes'][s]['sha']==m['sha']for s,(_,m)in entries.items())
            continue
        x,c,_=db.read([name]);gt=labels.get(name)
        ref=Reference(x,c,gt)
        original=luma(x)
        records=[]
        gray_rgb=torch.equal(original.round().repeat(1,3,1,1),(x*255.).round())
        for model in detectors:
            mask=model.input(x)
            gray_mask=mask if gray_rgb else model.predicted(original)
            records.append(dict(input=dict(sha='input',**ref.metrics(original,mask)),
                          input_gray=dict(sha='input_gray',**ref.metrics(original,gray_mask))))
        done={}
        if reuse:
            prev=[fetch(runs/t/file)for t in ('detections','dna_detections')]
            assert all(q['name']==name for q in prev)
            for j,d in enumerate(prev):
                for t in ['input','input_gray']:assert records[j][t]==d['outcomes'][t]
            for key in ('L','A','Zlocal_raw'):
                copies=[d['outcomes'][key]for d in prev]
                assert copies[0]['sha']==copies[1]['sha']==entries[key][1]['sha']
                done['A'if key=='A'else 'L',copies[0]['sha']]=copies
        for key,(p,meta)in entries.items():
            data=(p/meta['stream']).read_bytes();h=sha(data)
            assert h==meta['sha']and len(data)==meta['size']
            cachekey=('A' if key=='A'else 'L',h)
            if cachekey not in done:
                if key=='A':
                    q,im,_=wire.decode(A,data,'skip_local',cd.tmp)
                    assert sha(q.int().cpu().numpy().tobytes())==meta['integer_sha']
                else:_,_,im,_,_=cd.decode(data)
                yy=luma(im)
                if key=='A' and not project:
                    y=yy[0,0].cpu().numpy()
                    cuts=[dict(id=k,top=r.start,left=b.start,pixel=as_b64(y[r,b],'<f4'))for r,b,k in bounds(gt)]
                    write_once(patches/file,dict(name=name,sha=h,bytes=len(data),cuts=cuts))
                done[cachekey]=[dict(sha=h,**ref.metrics(yy,d.predicted(yy)))for d in detectors]
            for j,bundle in enumerate(records):bundle[key]=done[cachekey][j]
        for dest,scores in zip(jobs,records):
            data=dict(name=name,table=table,outcomes=scores)
            if table=='paired32':early_record(data,dest/file)
            else:write_once(dest/file,data)
        if i%8==0 or i+1==n:print('secondary',i+1,n,name,len(done),'distinct packets',flush=True)
    print('verified dual detection',table,n,'images',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('table')
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--n',type=int,required=True)
    parser.add_argument('--reuse',action='store_true')
    study_pair(**vars(parser.parse_args()))
