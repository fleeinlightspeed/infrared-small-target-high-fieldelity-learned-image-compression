"""Verify fresh-process memory and complete step parity of the packaged extension."""
import argparse
from pathlib import Path

from dynamic_controls import read, group
from dynamic_timing import describe
from verify_overnight import RESULTS, check_sources, load, write_table


INDEX = '726567e1da326fc15df8bd748c3da7450b32aa35ad1fc5b2313d1d3f6cf34fd9'


def audit(raw,root,out):
    reference = group(read(root/'test/details.csv'))
    meta = load(root/'test/audit.json')
    names = meta['splits']['test']['names']
    selected = [names[1]]+names[::8]
    assert len(names)==664 and len(selected)==len(set(selected))==84
    parity = group(read(out/'step_parity.csv'))
    table, details, workers = [], [], set()
    for key in ('L','S24','R2','R4'):
        for mode in (['fixed'] if key=='L' else ['fixed','mixed']):
            mixed = mode=='mixed'
            info = load(raw/(key+'_'+mode+'.json'))
            assert info['method']==key and info['mixed']==mixed
            assert info['release']==INDEX and info['reference']==meta['sha256']
            assert info['pid'] not in workers and info['errors_checked']==(8 if mixed else 0)
            workers.add(info['pid'])
            check_sources(info['source'])
            assert set(info['source'])=={'dynamic_backbone.py','check_dynamic_release.py',
                 'profile_transforms.py','bench_transform.py','stepcheck_dynamic.py'}
            data = info['records']
            assert len(data)==(68 if mixed else 84)
            graphs = {r['name']:r for r in info['graphs']}
            assert len(graphs)==6 and graphs['analysis']['calls']==len(data)
            assert (graphs['actor']['calls']>0)==(key!='L')
            if mixed:
                assert graphs['analysis']['graphs']>=2
                look = {(r['name'],int(r['steps']),r['empty']):r for r in parity[key]}
                assert len(look)==len(data)
            else:
                assert [r['name'] for r in data]==selected
                lookup = {r['name']:r for r in reference[key]}
            for pos,r in enumerate(data):
                given = r['info']
                assert 0<r['steady']<=r['full_allocated']<=r['full_reserved']
                assert 0<r['allocated']<=r['full_allocated']
                assert r['allocated']<=r['reserved']<=r['full_reserved']
                assert 0<r['encode_ms']<=r['total_ms'] and r['verify_ms']>0
                assert 0<given['bytes']<=given['baseline_bytes']
                if mixed:
                    row = look.pop((r['name'],given['steps'],str(r['empty'])))
                    assert all(str(given[k])==v for k,v in row.items() if k not in ('method','name','empty'))
                else:
                    row = lookup[r['name']]
                    assert given['sha256']==row['sha'] and given['luma_sha256']==row['luma_sha']
                    assert given['bytes']==int(row['size']) and given['integer_edits']==int(row['edits'])
                details.append(dict(method=key,mode=mode,order=pos,side=given['side'],steps=given['steps'],
                        sha=given['sha256'],**{k:v for k,v in r.items() if k!='info'}))
            if mixed:
                assert not look
            # All mixed-size calls count. For fixed input give first-use separately.
            region = data if mixed else data[1:]
            entry = dict(method=key,mode=mode,calls=len(region),actor_graphs=graphs['actor']['graphs'],
                         backbone_graphs=sum(r['graphs'] for r in graphs.values() if r['name']!='actor'),
                         steady_mib=data[-1]['steady']/2**20,**describe([r['total_ms'] for r in region]))
            for k in ['allocated','reserved','full_allocated','full_reserved']:
                entry[k+'_mib'] = max(r[k] for r in region)/2**20
                entry['first_'+k+'_mib'] = data[0][k]/2**20
            table.append(entry)
            print(key,mode,len(region),'enc / incl verify / reserved MiB',
                  *(round(entry[k+'_mib'],1) for k in ('allocated','full_allocated','full_reserved')))
    assert len(workers)==7 and len(details)==540
    write_table(out/'accelerated.csv',table)
    write_table(out/'accelerated_rows.csv',details)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('--root',type=Path,default=RESULTS/'dynamic-1227')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    audit(a.raw,a.root,a.out or a.root/'timing')
