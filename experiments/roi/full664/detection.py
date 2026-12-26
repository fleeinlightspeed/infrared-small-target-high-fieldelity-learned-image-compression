from pathlib import Path
import csv,json,hashlib,numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects,maximum_filter
D=Path('full664')
def read(p):return np.array(Image.open(p).convert('L'))
def cc(x):return label(x,np.ones((3,3)))
def hits(ids,sel):return len(np.unique(ids[sel & (ids>0)]))
def write(f,a):
    with (D/f).open('w') as fd:
        wr=csv.DictWriter(fd,fieldnames=a[0]);wr.writeheader();wr.writerows(a)
def main():
    rows=[];objects=[]
    old={r['i'] for r in json.load(open('boxes/inputs.json')) if r['set']=='NUDT' and r['score']}
    for i,r in enumerate(json.load(open(D/'manifest.json'))):
        key=Path(r['name']).stem; p=D/'maps'/key
        gt=read(D/'mask'/r['name'])>0
        assert gt.sum()==r['pixels']
        gid,ng=cc(gt)
        sel={m:read(p/(m+'.png'))>0 for m in ['pred','box','rot']}
        pid,nc=cc(sel['pred'])
        assert len(json.loads((p/'boxes.json').read_text())['axis'])==nc
        if i in old:
            assert np.array_equal(sel['pred'],read(Path('boxes/maps/NUDT')/str(i)/'prediction.png')>0)
        row=dict(i=i,name=r['name'],pilot=int(i in old),n=gt.size,t=gt.sum(),objects=ng,regions=nc,
                 false_regions=nc-hits(pid,gt),gt7_px=maximum_filter(gt,15,mode='constant').sum())
        for m,v in sel.items():
            assert not np.any(sel['pred']&~v)
            row[m+'_px']=v.sum();row[m+'_tp']=(gt&v).sum();row[m+'_hits']=hits(gid,v)
        rows.append(row)
        for j,sl in enumerate(find_objects(gid),1):
            o=(gid[sl]==j)
            objects.append(dict(i=i,name=r['name'],obj=j,area=int(o.sum()),**{m:int((v[sl]&o).sum()) for m,v in sel.items()}))
    write('detection.csv',rows);write('objects.csv',objects)
    def s(k):return sum(int(r[k]) for r in rows)
    print(len(rows),s('objects'),'targets',s('regions'),'predicted components',s('false_regions'),'without GT overlap',sum(not r['regions'] for r in rows),'empty')
    for m in sel:
        print(m,'hits',s(m+'_hits'),'area%',100*s(m+'_px')/s('n'),'recall%',100*s(m+'_tp')/s('t'),'total',s(m+'_px'),'tp',s(m+'_tp'))
    print('missing object on',sum(r['box_hits']<r['objects'] for r in rows),'images. GT7 area%',s('gt7_px')/s('n')*100)
if __name__=='__main__':main()
