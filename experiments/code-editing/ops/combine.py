"""Select a single constrained bitstream per image. No metric or label access."""
import argparse,hashlib,json
from pathlib import Path
from batch_select import options,root

paper=('L100_gao','L100_naive','L100_li02','L100_li')
integer=('TPair32','TLongZ','TPair16','Zlocal')
sources=(*integer,*paper)
choices={
 'L':(), 'Zlocal':('Zlocal',),'TPair32':('TPair32',),'TLongZ':('TLongZ',),
 'Z16_32':('TLongZ','Zlocal'),'Pair16_32':('TPair32','TPair16'),
 'either32':('TPair32','TLongZ'),'integers':integer,
 'Pair32_papers':('TPair32',*paper),'all':sources}
def calculate(n):
    assert n in (32,664)
    names=(root/'inputs/test.txt').read_text().splitlines()[:n]
    assert len(set(names))==n
    result={k:[]for k in choices}
    for name in names:
        available=options(name,sources,'L')
        anchor=available[0]
        valid=[e for e in available if e['size']<=anchor['size']]
        assert all(e['all_sse']<=anchor['all_sse']*1.01 for e in valid)
        for key,group in choices.items():
            subset=[e for e in valid if e['source']=='base'or e['source']in group]
            win=min(subset,key=lambda r:(r['score'],r['size']))
            assert win['size']<=anchor['size'] and win['score']<=anchor['score']
            result[key].append(win)
    return dict(n=n,decisions=result)
def create(table,n):
    assert table=='combine'+str(n)
    dest=root/'tables'/table
    dest.mkdir(exist_ok=True)
    result=calculate(n)
    save=dest/'choices.json'
    if save.is_file():assert json.loads(save.read_text())==result
    else:save.write_text(json.dumps(result,allow_nan=False))
    print(table,'saved without GT',len(choices)*n,'selected records',hashlib.sha256(save.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('n',type=int,choices=[32,664])
    size=p.parse_args().n
    create('combine'+str(size),size)
