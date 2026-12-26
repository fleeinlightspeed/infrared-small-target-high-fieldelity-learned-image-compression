"""Verify frozen records using the original image and prediction only, without any test annotations."""
import io,json,zlib,zipfile,hashlib,sys
from pathlib import Path
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from anchor_stream import unwrap
from fold_stream import parts_fold,wrap_fold,PROFILE,encode_fold

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def check():
    images=next(f for f in [root/'inputs/raw.zip',root.parent.parent/'inputs/raw.zip'] if f.is_file())
    names=(root/'inputs/test.txt').read_text().splitlines()
    hints=json.loads(zlib.decompress((root/'inputs/prediction.z').read_bytes()))
    assert len(names)==len(set(names))==664
    folder=root/'runs/extraA'
    assert json.loads((folder/'fold_fit/fit.json').read_text())['profile']==PROFILE
    total=[0,0]
    costs=0
    with zipfile.ZipFile(images)as db:
        for name in names:
            stem=Path(name).stem
            with Image.open(io.BytesIO(db.read(name)))as im:
                rgb=np.asarray(im.convert('RGB'),dtype=np.float32)/255.
            plane=(rgb[:,:,0]*.299+rgb[:,:,1]*.587+rgb[:,:,2]*.114)*255.
            core=np.zeros_like(plane,bool)
            core.flat[hints[name]]=True
            record=encode_fold(plane,core,PROFILE)
            costs+=len(record)
            for j,mode in enumerate(['test','matched']):
                path=folder/('fold_'+mode)
                frame=(path/(stem+'.bin')).read_bytes()
                meta=json.loads((path/(stem+'.json')).read_text())
                reference=(folder/mode/(stem+'_3.bin')).read_bytes()
                source=unwrap(reference)[0]
                assert parts_fold(frame)==(source,record)
                assert wrap_fold(source,record)==frame and len(frame)==len(reference)
                assert meta['reference']==sha(source) and meta['sha']==sha(frame)
                assert meta['name']==name and meta['side']==sha(record)and meta['num']==record[-1]
                total[j]+=len(frame)
    assert total==[576197,570804] and costs==5614
    print('Re-encoded both sets of 664 modulo records from images and MSHNet cues. Bytes',total,'trailer',costs)

if __name__=='__main__':check()
