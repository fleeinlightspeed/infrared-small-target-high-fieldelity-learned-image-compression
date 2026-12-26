"""Offline inspector using the exact floating-point output crops and transmitted indices."""
from residual_verify import *
from labels import FAST
def b64(q):return base64.b64encode(q.astype('uint8').tobytes()).decode()
def display(table,filename):
    folder=root/'tables'/table
    doc=loadj(folder/'filtered.json')
    n=doc['images']
    assert table.endswith(str(n))
    rows=[dict(r,title=FAST[r['label']])for r in doc['comparisons']if r['n']==n and r['reference']=='A']
    labels=[r['label']for r in rows]
    order=(root/'inputs/test.txt').read_text().splitlines()[:n]
    hints=json.loads(zlib.decompress(raw(root/'inputs/prediction.z')))
    content={};source=choose_set();assert source
    with zipfile.ZipFile(source/'raw.zip')as z:
        for name in order:
            stem=name[:-4]
            example=loadj(root/'tables/residual664/ordinary'/(stem+'.json'))
            gt=bitmap(example['gt']);pred=bitmap(sorted(hints[name]))
            true=f32(example['ref'])
            parts,area,ctr=groups(gt)
            patches=[];cuts=[]
            rgb=get_pixels(z,name,'RGB').astype('f')/255.
            pixels=np.rint(((rgb[:,:,0]*.299+rgb[:,:,1]*.587)+rgb[:,:,2]*.114)*255.)
            assert np.array_equal(pixels[gt],np.rint(true))
            for item in example['tiles']:
                x,y,j=item['left'],item['top'],item['id']
                s=np.s_[y:y+32,x:x+32];cuts.append(s)
                hit=np.any((parts==j)&pred)
                patches.append(dict(item,area=int(area[j-1]),hit=int(hit),ref=b64(pixels[s]),mask=b64(gt[s]),pred=b64(pred[s]),box=''))
            views=example['outputs']
            if doc['matched']:views.update(loadj(root/'tables/residual664/matched'/(stem+'.json'))['outputs'])
            if doc.get('block'):
                views['Block']=loadj(root/'tables/residual664/block_ordinary'/(stem+'.json'))['output']
                if doc['matched']:views['BudgetBlock']=loadj(root/'tables/residual664/block_matched'/(stem+'.json'))['output']
            folded={}
            if doc.get('fold'):
                from fold_stream import parts_fold,restore,PROFILE
                for split,mode,tag,neg in [('ordinary','test','Fold','Center'),('matched','matched','BudgetFold','BudgetCenter')]:
                    item=loadj(root/'tables/residual664'/('fold_'+split)/(stem+'.json'))
                    views[tag],views[neg]=item['output'],item['center']
                    packet=raw(OUT/('fold_'+mode)/(stem+'.bin'))
                    assert sha(packet)==views[tag]['sha']==views[neg]['sha']
                    side=parts_fold(packet)[1]
                    marks=restore(side,np.zeros((256,256),'f'),PROFILE)[1]
                    folded[tag]=folded[neg]=[np.flatnonzero(marks[s]).tolist()for s in cuts]
            opts={}
            for k,q in views.items():
                mse=(f32(q['target']).astype(float)-true.astype(float))**2
                sums=np.bincount(parts[gt],weights=mse,minlength=len(area)+1)[1:]
                obj=[round(ps(a,b),6)if a else None for a,b in zip(sums,area)]
                packet=q['bytes'];delta=packet-views['A']['bytes']
                aux=folded.get(k)
                if k in ['One','Three','Guided','Aligned','AlignedNet']:
                    phase='matched'if k.startswith('Aligned')else 'test'
                    kind=1 if k=='One'else 3
                    blob=raw(OUT/phase/(stem+f'_{kind}.bin'))
                    assert sha(blob)==q['sha']
                    _,_,indices=unwrap(blob)
                    aux=[np.flatnonzero(indices[s]).tolist()for s in cuts]
                if k in ('Block','BudgetBlock'):
                    from block_stream import separate
                    mode='block_test'if k=='Block'else 'block_matched'
                    blob=raw(OUT/mode/(stem+'.bin'))
                    assert sha(blob)==q['sha']
                    _,_,points=separate(blob)
                    aux=[np.flatnonzero(points[s]).tolist()for s in cuts]
                caption='同一文件'if q['sha']==views['A']['sha']else f'{delta:+} 字节'
                opts[k]=dict(sha=q['sha'],step=0,packet=packet,target=ps(float(mse.sum()),len(true)),obj=obj,pixel=q['cuts'],mark=aux,caption=caption)
                # Deduplicate only when all displayed values agree. Equal packets can have different postfilters.
                for other in opts:
                    if other==k:break
                    if opts[other].get('pixel')==q['cuts']:
                        del opts[k]['pixel'];opts[k]['ref']=other;break
            assert list(opts)==labels
            content[name]=dict(cuts=patches,options=opts)
    data=dict(rows=rows,labels=labels,pictures=content,anchor=False,fast=True,initial=('BudgetBlock'if doc['matched']else 'Block')if doc.get('block')else ('Aligned'if doc['matched']else 'Three'))
    given_fold=doc.get('fold')
    doc=(root/'ops/explorer.template.html').read_text()
    doc=doc.replace('DISTS ↓','逐目标 dB').replace('DISTS 衡量整图感知差异。原始文件计入所有帧头与步长字段。','逐目标列先计算各目标均方误差的均值，再转 dB。模型权重不计入逐图码率。')
    doc=doc.replace('<label><input type="checkbox" id="box">编码器框</label>','<input type="checkbox" id="box" hidden><label><input type="checkbox" id="correction">修正点</label>')
    doc=doc.replace('白色为框','粉点为位流中传输的位置')
    a=doc.index('<h3>如何选包');b=doc.index('</p>',a)
    doc=doc[:a]+'<h3>如何修正</h3><p>稀疏方案每个预测连通域传一个或至多三个亮度误差。误差块方案传局部低位宽补偿。仅解码卷积和 A 使用相同文件。背景量化采用训练时固定的参数。真值只用于事后评测。'+doc[b:]
    if given_fold:
        doc=doc.replace('仅解码卷积和 A 使用相同文件。','取模方案只传原亮度的余数。最近中心和取模使用相同文件，分别用最近中心和训练集拟合的四个系数恢复。仅解码卷积和 A 使用相同文件。')
    text=doc.replace('__PAYLOAD__',json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/'))
    (root/filename).write_text(text)
    print('interactive',filename,n,len(rows),len(text))
if __name__=='__main__':display(*sys.argv[1:])
