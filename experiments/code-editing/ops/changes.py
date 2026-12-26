"""Matched index changes and spatial support. This is a descriptive diagnostic."""
from analyze import *

def compare(tbl):
    table=root/'tables'/tbl
    groups=json.loads((table/'stats.json').read_text())
    assert groups['rows'][0]['label']=='L'
    active={k['label']:[] for k in groups['rows'][1:]}
    templates={}
    for key in active:
        tag,kind=key.rsplit('_',1)
        if tag not in templates:
            templates[tag]=json.loads((table/'evaluated'/tag/'chosen.json').read_text())
    for name in groups['names']:
        base=run/'indices'/name[:-4]
        meta=json.loads(base.with_suffix('.json').read_text())
        assert meta['name']==name and meta['sha']==hashlib.sha256(base.with_suffix('.npz').read_bytes()).hexdigest()
        with np.load(base.with_suffix('.npz'),allow_pickle=False)as f:
            q0,r0,Z,box,near=(f[k] for k in ('q','z','Z','box','adjacent'))
        assert box.shape==near.shape==(1,16,16)
        for key in active:
            tag,kind=key.rsplit('_',1)
            conf=templates[tag][name]
            assert conf['base']['sha']==meta['base']
            opt=conf[kind]
            if opt['sha']==meta['base']:q,r=q0,r0
            elif opt['sha']==meta['Z']:q,r=Z,r0
            else:
                file=run/tag/(opt['stream'][:-4]+'.npz')
                with np.load(file,allow_pickle=False)as f:
                    q,r=f['q'],f['r']
                    assert opt['dy']==float(f['dy']) and opt['zidx']==int(f['idx'])
            moved=(q!=q0);live=np.any(q,axis=(1,2));before=np.any(q0,axis=(1,2))
            assert q.shape==q0.shape and r.shape==r0.shape
            d=dict(label=key,name=name,dy=opt['dy'],dz=opt['dz'],step=opt['step'],
                reused=int(meta['base']==opt['sha']),qsize=q.size,rsize=r.size,
                y_integer=int(moved.sum()),z_integer=int((r!=r0).sum()),
                y_dequantized=int((q.astype('f')*np.float32(opt['dy'])!=q0).sum()),
                z_dequantized=int((r.astype('f')*np.float32(opt['dz'])!=r0).sum()),
                y_cells=int(np.any(moved,axis=0).sum()),
                bbox_cells=int(box.sum()),padded_cells=int(near.sum()),
                y_inside_box=int((moved & (box>0)).sum()),y_inside_near=int((moved & (near>0)).sum()),
                y_nonzero=int(np.count_nonzero(q)),y_origin_nonzero=int(np.count_nonzero(q0)),
                newly_active=int(np.count_nonzero(live&~before)),removed=int(np.count_nonzero(~live&before)))
            active[key].append(d)
    out=[]
    for key,rows in active.items():
        n=len(rows)
        def totals(k):return sum(r[k]for r in rows)
        total=totals('y_integer')
        out.append(dict(label=key,n=n,adopted=n-totals('reused'),y_n=rows[0]['qsize'],z_n=rows[0]['rsize'],
            y_integer_mean=total/n,y_integer_median=float(np.median(v(rows,'y_integer'))),
            z_integer_mean=totals('z_integer')/n,y_changed=totals('y_dequantized')/n,
            z_changed=totals('z_dequantized')/n,indeed_changed=sum(r['y_integer']>0 for r in rows),
            y_cells_mean=totals('y_cells')/n,inside_box_pct=totals('y_inside_box')*100/total if total else None,
            inside_near_pct=totals('y_inside_near')*100/total if total else None,
            box_area_pct=100*totals('bbox_cells')/(256*n),near_area_pct=100*totals('padded_cells')/(256*n),
            active_new=totals('newly_active')/n,active_off=totals('removed')/n))
    output(table/'index_changes.csv',out)
    output(table/'index_by_frame.csv',[r for seq in active.values() for r in seq])
    (table/'index_changes.json').write_text(json.dumps(out,indent=1,allow_nan=False))
    print('compared',len(active),n,'images',tbl)

if __name__=='__main__':
    for tbl in sys.argv[1:]:compare(tbl)
