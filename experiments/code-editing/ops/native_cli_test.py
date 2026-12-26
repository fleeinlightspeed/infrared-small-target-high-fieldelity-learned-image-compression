"""Check the public single-image entry point against a 512-pixel training sample."""
import argparse,hashlib,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
src=root/'src'
name=(root/'inputs/native/train.txt').read_text().splitlines()[0]
stem=name[:-4]
def load(f):return json.loads(f.read_text())
def compare(data):
    assert data['filename']==name and data['strict'] and data['core']>0
    gold=load(root/'runs/Native_train_search'/(stem+'.json'))
    assert data['core']==gold['core'] and data['box']==gold['box']
    refs=gold['choices']
    expected={('L','base'):refs['L']}
    for method,tag in [('Z','Z16'),('Pair16','Pair16'),('LongZ','Z32'),('Pair32','Pair32')]:
        expected[method,'raw']=refs[tag]
    expected['Mix','raw']=min((refs['Z16'],refs['Pair16']),key=lambda r:(r['score'],r['size']))
    for method in ('Gao','Li02'):
        paper=load(root/'runs'/('Native_train_'+method.lower())/(stem+'_selection.json'))
        for policy in ('raw','cap'):expected[method,policy]=paper[policy]
    assert len(expected)==len(data['files'])
    for rec in data['files']:
        key=(rec['method'],rec['kind'])
        ref=expected.pop(key)
        assert rec['sha']==ref['sha'] and rec['bytes']==ref['size'],key
        assert rec['height']==rec['width']==512 and rec['bpp']==ref['size']/32768.
    assert not expected
    print('Matched',len(data['files']),'native outputs, including switch of packet format and integer fallback')
def run(verify):
    record=root/'checks/cli_native512.json'
    if verify:return compare(load(record))
    assert not record.exists()
    with tempfile.TemporaryDirectory()as temp:
        base=Path(temp)
        with zipfile.ZipFile(root/'inputs/native/raw.zip')as z:(base/name).write_bytes(z.read(name))
        out=base/'encoded'
        subprocess.run([sys.executable,'-u',str(src/'one_image.py'),str(base/name),str(out),
                      '--methods','Z','Pair16','LongZ','Pair32','Mix','Gao','Li02'],check=True)
        summary=out/'summary.json'
        compare(load(summary))
        files=sorted(out.glob('*.bin'))
        dec=base/'decoded'
        subprocess.run([sys.executable,'-u',str(src/'decode_image.py'),*map(str,files),
                      '--output',str(dec),'--summary',str(summary)],check=True)
        for f in files:
            assert f.with_suffix('.npy').read_bytes()==(dec/(f.stem+'.npy')).read_bytes()
        record.write_bytes(summary.read_bytes())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    run(**vars(p.parse_args()))
