"""Self-contained data viewer. Grayscale tiles are direct samples of decoder luma."""
import json,sys,html,csv,math,hashlib,base64
import numpy as np
from pathlib import Path
from labels import short
from analyze import root
def read_part(table):
    d=root/'tables'/table
    info=json.loads((d/'stats.json').read_text())
    audit=json.loads((d/'audit.json').read_text())
    rows=[{**s,**t,'title':short(s['label'])} for s,t in zip(info['rows'],audit['rows'])if s['label']==t['label']]
    assert len(rows)==len(info['rows'])
    samples=json.loads((d/'patches.json').read_text())
    assert list(samples)==info['names']
    assert all(set(r['label']for r in rows)==set(s['options'])for s in samples.values())
    if (d/'evaluated').is_dir():
        labels=[r['label']for r in rows]
        for item in labels:
            if item==labels[0]:tag,kind=labels[1].rsplit('_',1)[0],'base'
            else:tag,kind=item.rsplit('_',1)
            with (d/'evaluated'/tag/'objects.csv').open(encoding='utf-8-sig')as f:
                records={(r['name'],int(r['obj'])):r for r in csv.DictReader(f) if r['kind']==kind}
            assert len(records)==rows[0]['objects']
            for name,picture in samples.items():
                values=[]
                for c in picture['cuts']:
                    entry=records[name,c['id']]
                    assert c.setdefault('area',int(entry['area']))==int(entry['area'])
                    assert c.setdefault('hit',int(entry['hit']))==int(entry['hit'])
                    mse=float(entry['mse'])
                    values.append(round(10*math.log10(65025/mse),6) if mse else None)
                picture['options'][item]['obj']=values
        for picture in samples.values():
            # If a packet is reused, keep a single copy of its exact decoded array.
            seen={}
            for label,value in picture['options'].items():
                prior=seen.get(value['sha'])
                if prior is not None:
                    assert value['pixel']==picture['options'][prior]['pixel']
                    value['ref']=prior
                    del value['pixel']
                else:seen[value['sha']]=label
    return rows,samples

def anchor(samples):
    file=root/'runs'/'originalA'
    def csvrows(key):
        with (file/(key+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
    reference={q['name']:q for q in csvrows('results')}
    errors={(q['name'],int(q['obj'])):q for q in csvrows('objects')}
    for name,record in samples.items():
        r=reference[name]
        stem=name[:-4]
        data=json.loads((root/'runs'/'A_tiles'/(stem+'.json')).read_text())
        raw=(file/'packets'/(stem+'.bin')).read_bytes()
        assert len(raw)==data['bytes']==int(r['bytes'])
        assert hashlib.sha256(raw).hexdigest()==r['sha']==data['sha']
        assert data['name']==name and len(data['cuts'])==len(record['cuts'])==int(r['object_count'])
        pixels=[];scores=[];tot=0.
        for a,b in zip(data['cuts'],record['cuts']):
            assert all(a[k]==b[k]for k in ('left','top','id'))
            o=errors[name,b['id']]
            assert int(o['area'])==b['area'] and int(o['hit'])==b['hit']
            p=np.frombuffer(base64.b64decode(a['pixel'],validate=True),dtype='<f4')
            assert p.shape==(1024,)and np.isfinite(p).all() and p.min()>=0 and p.max()<=255.001
            mse=float(o['mse']);tot+=int(o['area'])*mse
            scores.append(round(10*math.log10(65025/mse),6)if mse>0 else None)
            pixels.append(a['pixel'])
        assert math.isclose(tot,float(r['target_sse']))
        record['options']['A']=dict(sha=data['sha'],step=0,packet=len(raw),
            target=10*math.log10(65025*int(r['target_px'])/tot),pixel=pixels,obj=scores)
    print('verified A tiles',len(samples),'images')

def make(table,filename,project=None,*a_studies):
    rows,samples=read_part(table)
    if project:
        extra,comp=read_part(project)
        assert list(comp)==list(samples)
        def restored(opts):
            for rec in opts.values():
                if 'ref'in rec:rec['pixel']=opts[rec.pop('ref')]['pixel']
            return opts
        new=[q['label']for q in extra if q['label'].startswith('T') and q['label'].endswith('_raw')]
        assert new and all(q['longer']==0 for q in extra if q['label']in new)
        rows.extend(q for q in extra if q['label']in new)
        for k,a in samples.items():
            b=comp[k]
            assert a['cuts']==b['cuts']
            opt=restored(a['options']);addon=restored(b['options'])
            assert opt['L']==addon['L']and opt['Zlocal_raw']==addon['Zlocal_raw']
            for t in new:opt[t]=addon[t]
            seen={}
            for label,r in opt.items():
                if r['sha']in seen:
                    prior=seen[r['sha']]
                    assert opt[prior]['pixel']==r['pixel'] and opt[prior]['obj']==r['obj']
                    r['ref']=prior
                    del r['pixel']
                else:seen[r['sha']]=label
    with_anchor=rows[0]['label']=='L'and all((root/'runs/A_tiles'/(k[:-4]+'.json')).exists()for k in samples)
    control=None
    if with_anchor:
        anchor(samples)
        comparables={}
        for kind in [table]+([project]if project else []):
            for x in json.loads((root/'tables'/kind/'versus_A.json').read_text()):
                comparables[x['label']]=x
        control=comparables['A']
        for r in rows:
            k=r['label']
            a=comparables[k]
            assert r['bytes']==a['bytes'] and math.isclose(r['target'],a['target'])
            r['relative']=a
            if k.startswith('L100_'):r['title']='L + '+r['title']
    for dataset in a_studies:
        assert with_anchor and project
        new,pictures=read_part(dataset)
        assert new[0]['label']=='A' and list(pictures)==list(samples)
        assert all(r['label']not in {s['label']for s in rows}for r in new[1:])
        rows.extend(new[1:])
        for key,original in samples.items():
            assert original['cuts']==pictures[key]['cuts']
            opt=restored(original['options'])
            addon=restored(pictures[key]['options'])
            other=addon.pop('A')
            assert other['sha']==opt['A']['sha'] and other['pixel']==opt['A']['pixel'] and other['obj']==opt['A']['obj']
            opt.update(addon)
            seen={}
            for k,v in opt.items():
                if v['sha']in seen:
                    ref=seen[v['sha']]
                    assert v['pixel']==opt[ref]['pixel'] and v['obj']==opt[ref]['obj']
                    v['ref']=ref
                    del v['pixel']
                else:seen[v['sha']]=k
    out={'rows':rows,'pictures':samples,'labels':[s['label']for s in rows],'anchor':with_anchor,
         'compareA':control,'direct':list(a_studies)}
    text=(root/'ops'/'explorer.template.html').read_text().replace('__PAYLOAD__',json.dumps(out,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
    (root/filename).write_text(text,encoding='utf-8')
    print('viewer',filename,len(rows),len(samples),len(text))
if __name__=='__main__':make(*sys.argv[1:])
