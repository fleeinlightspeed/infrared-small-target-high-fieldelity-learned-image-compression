"""End-to-end test of single-image inference using already-frozen dataset outputs."""
import sys,subprocess,tempfile,zipfile,json,argparse,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
ref={'L':('paired32','Zlocal'),'Z':('paired32','Zlocal'),'Gao':('paired32','L100_gao'),
     'GaoFixed':('paired32','L100_naive'),'Li02':('paired32','L100_li02'),'Li25':('paired32','L100_li'),
     'Switch':('local32','Project_Switch'),'Pair16':('joint32','TPair16'),'LongZ':('joint32','TLongZ'),
     'Mix':('joint32','TMix'),'Pair32':('factor32','TPair32'),'GaoGrid':('grid32','L7')}

def compare(report):
    record=json.loads(report.read_text())
    name=record['filename']
    assert name=='001114.png' and record['core']==25 and record['box']==833
    assert record['strict']
    checked=[]
    for r in record['files']:
        method=r['method'];policy=r['kind']
        table,tag=ref[method]
        item=json.loads((root/'tables'/table/'evaluated'/tag/'chosen.json').read_text())[name][policy]
        assert r['sha']==item['sha'] and item['size']==r['bytes'],(method,policy)
        f=root/'runs'/tag/'packets'/item['stream']
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha']
        checked.append((method,policy,r['bytes']))
    print(report.name,len(checked),'single-image outputs exactly matched',checked)
    return record
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['paper','joint','grid'])
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    result=root/'checks'/('cli_'+args.group+'.json')
    if not args.verify:
        assert not result.exists(),result
        methods={'paper':['Gao','GaoFixed','Li02','Li25','Switch'],
                 'joint':['Z','Pair16','Pair32','LongZ','Mix'],'grid':['GaoGrid']}[args.group]
        with tempfile.TemporaryDirectory()as tmp:
            q=Path(tmp);f=q/'001114.png'
            with zipfile.ZipFile(root/'inputs/raw.zip')as z:f.write_bytes(z.read(f.name))
            subprocess.run([sys.executable,'-u',str(root/'src'/'one_image.py'),str(f),str(q/'out'),
                   '--methods',*methods],check=True)
            note=q/'out/summary.json'
            data=compare(note)
            for r in data['files']:
                payload=(q/'out'/(r['method']+'_'+r['kind']+'.bin')).read_bytes()
                assert len(payload)==r['bytes'] and hashlib.sha256(payload).hexdigest()==r['sha']
            # Separate process receives no original, mask, or integer archive.
            files=sorted((q/'out').glob('*.bin'))
            subprocess.run([sys.executable,'-u',str(root/'src'/'decode_image.py'),*map(str,files),
                          '--output',str(q/'separate'),'--summary',str(note)],check=True)
            for f in files:
                assert (q/'separate'/(f.stem+'.npy')).read_bytes()==f.with_suffix('.npy').read_bytes()
            result.write_bytes(note.read_bytes())
    else:
        compare(result)
