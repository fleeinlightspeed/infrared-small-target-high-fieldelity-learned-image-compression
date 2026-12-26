"""CPU-only reproduction of all tabular summaries, with a disposable output directory.

Use Python 3.11+ with NumPy and SciPy. No unpickling of models, SSH, data download or file edits.
"""
from pathlib import Path
import argparse,json,tempfile,sys,hashlib,contextlib,io,csv
import analyze,packets,extra,rate_gap,vs_a,changes,task_scores,verify_batch
from confirm_values import compare
root=analyze.root
def load(f):return json.loads(f.read_text(encoding='utf-8'))

def exported(path,temp):
    delta=[]
    for f in sorted(temp.glob('*.json')):
        compare(load(path/f.name),load(f),delta)
    count=0
    for f in sorted(temp.glob('*.csv')):
        a=extra.read(path/f.name);b=extra.read(f)
        assert len(a)==len(b)>0,(path,f.name)
        for line,other in zip(a,b):
            assert line.keys()==other.keys()
            for k,x in line.items():
                y=other[k]
                if x!=y:compare(float(x),float(y),delta)
        count+=len(a)
    return count,max(delta,default=0.)

def screen_check(path):
    import screen
    data=load(path/'screen.json')
    assert len(set(q['images']for q in data))==1
    n=data[0]['images'];tags=[a['tag']for a in data]
    with tempfile.TemporaryDirectory()as folder:
        temp=Path(folder)
        with contextlib.redirect_stdout(io.StringIO()):
            screen.evaluate(str(temp),n,tags)
            if (path/'budgets.json').exists():
                import joint_stats
                joint_stats.main(str(temp),'train',n,tags)
        count,delta=exported(path,temp)
        print(path.name,n,'training images',len(tags),'methods',count,'rows',
              'max float difference %.3g'%delta,flush=True)

def author_check():
    import author_stats
    path=root/'tables'/'author'
    with tempfile.TemporaryDirectory()as folder:
        temp=Path(folder);previous=author_stats.root
        try:
            author_stats.root=temp
            with contextlib.redirect_stdout(io.StringIO()):
                author_stats.generate(['001114','kodim01'])
        finally:author_stats.root=previous
        count,delta=exported(path,temp/'tables/author')
        print('author',count,'rows','max float difference %.3g'%delta,flush=True)

def snapshot(path):
    stat=load(path/'stats.json');tags=list(stat['notes']);names=stat['names'];n=len(names)
    assert names==(root/'inputs/test.txt').read_text().splitlines()[:n]
    assert set(tags)=={sub.name for sub in (path/'evaluated').iterdir() if sub.is_dir()}
    checksums=0
    for t in tags:
        folder=path/'evaluated'/t
        live=analyze.run/t
        base=load(live/'chosen.json')
        selected=load(folder/'chosen.json')
        assert list(selected)==names
        for v in names:
            assert set(base[v])==set(selected[v])
            for k,out in selected[v].items():
                assert out['sha']==base[v][k]['sha']
                checksums+=1
        for kind in ['results.csv','objects.csv','dists.csv']:
            valid=set(names)
            f=extra.read(folder/kind)
            g=[r for r in extra.read(live/kind) if r['name'] in valid]
            assert len(f)==len(g)>0
            for a,b in zip(f,g):
                assert set(a)==set(b)
                for key in a:
                    if a[key]!=b[key]:
                        # Same trial may be independently decoded twice on the same host.
                        # Compare recorded metrics, not repeated wall-clock times.
                        assert key=='seconds' or abs(float(a[key])-float(b[key]))<1.e-10,(t,kind,a['name'],key)
    return stat,tags,n,checksums

def recheck(path,pack):
    stat,tags,n,checksums=snapshot(path)
    if (path/'vs_a_splits.json').is_file():
        import a_split
        a_split.same_a(path.name,verify=True)
    if (path/'original_a.json').is_file():
        import compare_a
        compare_a.verify(path.name,check=True)
        if path.name.startswith('simple'):
            import plain_check
            plain_check.verify()
            plain_check.verify(n,'test')
    with tempfile.TemporaryDirectory()as temp:
        temp=Path(temp)
        (temp/'evaluated').symlink_to(path/'evaluated',target_is_directory=True)
        with contextlib.redirect_stdout(io.StringIO()):
            prev=analyze.run
            try:
                analyze.run=path/'evaluated'
                analyze.aggregate(temp,tags)
            finally:analyze.run=prev
            packets.run_audit(str(temp),tags)
            extra.compare(str(temp))
            if pack:verify_batch.verify(0,n,tags)
            secondary=[('rate_gap.json',rate_gap.build),('versus_A.json',lambda d:vs_a.compare('originalA',d)),
                     ('index_changes.json',changes.compare),('detector.json',lambda d:task_scores.evaluate(d,'detections' if not path.name.startswith('joint')else 'joint_detections')),
                     ('dna.json',lambda d:task_scores.evaluate(d,'dna_detections' if not path.name.startswith('joint')else 'dna_joint_detections'))]
            for fn,fnc in secondary:
                if (path/fn).exists():fnc(str(temp))
            if (path/'context.json').exists():
                import context_stats
                context_stats.run_stats(str(temp))
            for stem in ('detector','dna'):
                if (path/(stem+'_centers.json')).exists():
                    import verify_predictions
                    verify_predictions.summarize(temp,stem,origin=path)
            if (path/'robustness.json').exists():
                import robustness
                robustness.inspect(str(temp))
            if (path/'factorial.json').exists():
                import interaction
                interaction.study(str(temp))
            if (path/'budgets.json').exists():
                import joint_stats
                joint_stats.main(str(temp),'test',n,[a['tag']for a in load(path/'budgets.json')])
        count,delta=exported(path,temp)
        print(path.name,n,'images',checksums,'selections',count,'rows',
              'max float difference %.3g'%delta,flush=True)

def verify_manifest():
    manifest=root/'SHA256SUMS'
    count=0
    for line in manifest.read_text().splitlines():
        digest,name=line.split('  ',1)
        f=root/name
        assert f.is_file()and not f.is_symlink()and root in f.resolve().parents
        with f.open('rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==digest,name
        count+=1
    print('verified',count,'files')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',action='store_true')
    p.add_argument('--packets',action='store_true')
    p.add_argument('tables',nargs='*')
    args=p.parse_args()
    if args.manifest:verify_manifest()
    names=args.tables or [p.parent.name for p in sorted((root/'tables').glob('*/stats.json'))
                           if (p.parent/'evaluated').is_dir() and (p.parent/'details.json').exists()]
    if not args.tables:
        names.extend(p.parent.name for p in sorted((root/'tables').glob('*/screen.json')))
        names.extend(p.parent.name for p in sorted((root/'tables').glob('*/pooled.json')))
        names.extend(p.parent.name for p in sorted((root/'tables').glob('*/combination.json')))
        names.extend(p.parent.name for p in sorted((root/'tables').glob('*/rescue.json')))
        names.extend(p.parent.name for p in sorted((root/'tables').glob('*/filtered.json')))
        if (root/'tables/fastNative201/native_fast.json').exists():names.append('fastNative201')
        if (root/'tables/author/audit.json').exists():names.append('author')
        for row in (root/'checks').glob('cli_*.json'):
            if row.name=='cli_native512.json':
                import native_cli_test
                native_cli_test.compare(load(row))
                continue
            import one_test
            one_test.compare(row)
        import check_overlap
        for folder in sorted((root/'checks').glob('interrupted_grid*')):
            if not folder.is_dir():continue
            count={'interrupted_grid016':13,'interrupted_grid022':12}.get(folder.name)
            if count is None:count=load(folder/'retry.json')['count']
            if count:check_overlap.compare(folder.name,'L7',count)
        for interruption,tag,n in [('interrupted_000633','Lfull_gao',9),('interrupted_000961','L100_gao',3)]:
            samples=sorted((root/'checks'/interruption).glob('*.npz'))
            if not samples:continue
            import numpy as np
            assert len(samples)==n
            for f in samples:
                with np.load(f,allow_pickle=False)as a,np.load(root/'runs'/tag/f.name,allow_pickle=False)as b:
                    assert set(a.files)==set(b.files)=={'q','r','idx','dy'}
                    for key in a.files:assert np.array_equal(a[key],b[key])
            print(interruption,n,'overlapping checkpoints verified')
        names.extend(p.parent.name for p in sorted((root/'tables').glob('*/external.json')))
        if (root/'checks/shared_compare.json').exists():
            import shared_check
            shared_check.check()
        if (root/'checks/single_prefix/proof.json').exists():
            import prefix_check
            prefix_check.check()
        if (root/'checks/native_storage.json').is_file():
            tests=load(root/'checks/native_storage.json')
            unique=set()
            for item in tests:
                key=item['name'],item['method']
                assert key not in unique
                unique.add(key)
                file=root/'runs/Native_train_search'/(Path(key[0]).stem+'.json')
                choice=load(file)['choices'][key[1]]
                assert choice['sha']==item['sha'] and len(choice['trace']['trajectory'])==item['rounds']
            assert len(unique) in (4,8)
            print('host pool',len(unique),'independent choices matched')
        if (root/'checks/fast_summary.json').exists():
            import fast_stats
            fast_stats.timed(verify=True)
        if (root/'checks/timing_summary.csv').exists():
            import timing
            timing.verify()
    assert names
    for tbl in names:
        path=root/'tables'/tbl
        if tbl=='author':author_check()
        elif tbl=='fastNative201':
            import check_quick_native
            check_quick_native.main(verify=True)
        elif (path/'filtered.json').exists():
            import residual_stats,residual_verify
            cfg=load(path/'filtered.json')
            block=cfg.get('block',False)
            base=('budget'if cfg['matched']else 'block')if block else ('aligned'if cfg['matched']else 'residual')
            fold=cfg.get('fold',False)
            if fold:base='phase'
            assert tbl==base+str(cfg['images'])
            residual_stats.run_check(cfg['images'],cfg['matched'],True,block,fold)
            residual_verify.verify(cfg['images'],cfg['matched'])
        elif (path/'screen.json').exists():screen_check(path)
        elif (path/'combination.json').exists():
            import combine_stats
            combine_stats.stats(tbl,check=True)
        elif (path/'rescue.json').exists():
            import rescue_stats
            rescue_stats.study(check=True)
        elif (path/'external.json').exists():
            import native_stats
            native_stats.verify(0,2,'train')
            native_stats.analyze(tbl,load(path/'external.json')['n'],verify_only=True)
        elif (path/'pooled.json').exists():
            import batch_stats
            batch_stats.study(tbl,load(path/'pooled.json')['reference'],write=False)
        else:recheck(path,args.packets)

if __name__=='__main__':
    main()
