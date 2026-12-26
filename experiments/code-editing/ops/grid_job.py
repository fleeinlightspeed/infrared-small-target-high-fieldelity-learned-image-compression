"""One bounded Gao grid calculation. Preserve and compare any interrupted trial.

The per-trial numerical implementation is in src/grid_slice.py. Only the CUDA
execution mode changes on a failed graph run, never the image, seed, rate or loss.
"""
import os,sys,subprocess,shutil,json,zipfile,argparse
from pathlib import Path
import grid_export
import check_overlap
home=Path(__file__).resolve().parents[1]
levels=(0,-1,1,-2,2,-3,3)
def prefix(stem,idx):return stem+f'_z{idx:+d}'
def complete(stem,idx):return (home/'runs/L7/packets'/(prefix(stem,idx)+'.json')).is_file()
def process(start,count,level,mode):
    argv=[sys.executable,'-u','src/grid_slice.py','--arch','L','--tag','L7',
         '--start',str(start),'--n',str(count),'--level',str(level)]
    env=dict(os.environ,CE_GRAPH=str(mode))
    history=[]
    print('slice',start,count,level,'graph',mode,flush=True)
    with subprocess.Popen(argv,cwd=home,env=env,stderr=subprocess.STDOUT,
                          stdout=subprocess.PIPE,text=True) as child:
        for s in child.stdout:
            print(s,end='',flush=True)
            history.append(s)
    return child.returncode,''.join(history)

def preserve(level,position,name,history):
    key='grid_'+('p'if level>=0 else 'm')+str(abs(level))+f'_{position+1:03d}'
    archive='interrupted_'+key
    folder=home/'checks'/archive
    folder.mkdir(exist_ok=False,parents=True)
    src=home/'runs/L7'
    sel=prefix(name[:-4],level)
    assert not (src/(sel+'.json')).exists(),'A completed optimization needs separate review'
    states=sorted(src.glob(sel+'_s*.npz'))
    (folder/'prior.log').write_text(history)
    for f in states:
        with zipfile.ZipFile(f)as z:assert z.testzip()is None
        shutil.copyfile(f,folder/f.name)
    record=dict(level=level,index=position,filename=name,tag='L7',count=len(states))
    (folder/'retry.json').write_text(json.dumps(record,indent=1))
    print('preserved',archive,record,flush=True)
    return archive,len(states)

def run(offset,level,chunk,stop):
    assert os.getenv('CE_STRICT')=='1'
    assert level in levels and 1<=offset<32 and 1<=chunk<=8
    names=(home/'inputs/test.txt').read_text().splitlines()[:32]
    cuts=levels[levels.index(level):]
    assert stop in cuts
    for idx in cuts[:cuts.index(stop)+1]:
        current=offset if idx==level else 1
        assert all(complete(name[:-4],idx)for name in names[:current])
        while current<32:
            end=min(32,current+chunk-current%chunk)
            rc,log=process(current,end-current,idx,1)
            if rc:
                if 'an illegal memory access was encountered'not in log:
                    raise RuntimeError('New failure, preserve trial for review')
                first=next(i for i in range(current,end)if not complete(names[i][:-4],idx))
                arch,n=preserve(idx,first,names[first],log)
                rc,_=process(first,1,idx,0)
                if rc:raise RuntimeError('Independent eager trial failed')
                if n:check_overlap.compare(arch,'L7',n)
                end=first+1
            for f in grid_export.list_files(idx,current,end-current):
                assert f.is_file()
            current=end
            print('checked through',idx,current,flush=True)
        assert len(list(grid_export.list_files(idx,0,32)))==32*31
        print('complete grid level',idx,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--offset',type=int,required=True)
    parser.add_argument('--level',type=int,required=True)
    parser.add_argument('--chunk',type=int,default=4)
    parser.add_argument('--stop',type=int,default=3)
    run(**vars(parser.parse_args()))
