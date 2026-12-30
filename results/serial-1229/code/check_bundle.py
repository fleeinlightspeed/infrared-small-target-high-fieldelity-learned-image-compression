"""Exercise the user-facing verification entry points in a clean scratch directory."""
import csv,json,subprocess,tempfile,zipfile,os,sys,hashlib,math,re
from pathlib import Path
from report import ROOT,read
from check_legacy import hashfile
def verify_table(original,fresh):
    if original.read_bytes()==fresh.read_bytes():return
    # NumPy 1.26 and 2.x can differ by a few final bits of a derived log ratio.
    # Packet hashes, identifiers, integer counts and original archive checksums are always exact.
    assert original.suffix=='.csv',original.name
    def rows(p):
        with p.open(encoding='utf-8-sig') as src:return list(csv.reader(src))
    left,right=rows(original),rows(fresh)
    assert len(left)==len(right) and left[0]==right[0],original.name
    numerical=re.compile(r'[+-]?\d+\.\d+(?:[eE][+-]?\d+)?')
    maximum=0.
    for i,(a,b) in enumerate(zip(left,right)):
        assert len(a)==len(b),original.name
        for k,(x,y) in enumerate(zip(a,b)):
            if x==y:continue
            assert numerical.fullmatch(x) and numerical.fullmatch(y),(original.name,i,k,x,y)
            maximum=max(maximum,abs(float(x)-float(y)))
            assert math.isclose(float(x),float(y),rel_tol=0,abs_tol=1e-12),(original.name,i,k,x,y)
    print(original.name,'largest absolute difference after rebuilding',maximum)
def run():
    src=ROOT/'FTIC-serial-1229-results.zip'
    assert hashfile(src)==src.with_suffix('.zip.sha256').read_text().split()[0]
    with tempfile.TemporaryDirectory(prefix='ftic-serial-bundle-') as d:
        with zipfile.ZipFile(src) as z:
            for name in z.namelist():
                assert Path(d,name).resolve().is_relative_to(d) and name.startswith('FTIC-serial-1229/')
            z.extractall(d)
        pkg=Path(d)/'FTIC-serial-1229'
        subprocess.run(['sha256sum','--check','--quiet','SHA256SUMS'],cwd=pkg,check=True)
        x=pkg/'results/serial-1229';code=x/'code'
        clean=os.environ.copy();clean.pop('PYTHONPATH',None)
        subprocess.run([sys.executable,str(code/'record_check.py')],env=clean,cwd=pkg,check=True)
        assert read(ROOT/'serial_check.json')==read(x/'serial_check.json')
        subprocess.run([sys.executable,str(code/'check_metrics.py')],env=clean,cwd=pkg,check=True)
        subprocess.run([sys.executable,str(code/'packet_audit.py')],env=clean,cwd=pkg,check=True)
        assert read(ROOT/'saturday_packets.json')==read(x/'saturday_packets.json')
        for script,args,outputs in [('upstream_review.py',[],['upstream_review.csv','delta_replay.csv']),
                                    ('direct_boundary.py',[],['direct_boundary.csv']),
                                    ('necessity.py',[],['necessary_hold.csv','necessary_other.csv','necessary_images.csv']),
                                    ('proxy_budget.py',[],['necessary_budget.csv']),
                                    ('direct_interaction.py',[],['direct_interaction.csv']),
                                    ('decision_matrix.py',['--no-figure'],['decision_matrix.csv']),
                                    ('saturday_search.py',[],['saturday_search32.csv']),
                                    ('older_check.py',['archive'],['old_raw_cap.csv','saturday_real.csv']),
                                    ('older_pairs.py',['all'],['saturday_comparisons.csv','pair32_vs_longZ.csv']),
                                    ('saturday_archive.py',[],['saturday_archive.csv','saturday_archive.json']),
                                    ('a_cap_audit.py',[],['a_gate.csv','a_gate_pairs.csv','a_syntax.csv']),
                                    ('a_packet_check.py',[],['a_packet_check.csv','a_budget_detail.csv'])]:
            subprocess.run([sys.executable,str(code/script),*args],env=clean,cwd=pkg,check=True,
                           stdout=subprocess.DEVNULL)
            for name in outputs:
                verify_table(ROOT/name,x/name)
        for label in ['side_fit','side664']:
            artifact=x/(label+'.csv')
            if not artifact.exists():continue
            with artifact.open(encoding='utf-8-sig') as f:
                key=list(csv.DictReader(f))[-1]['arm']
            script,arg=('side_fit_check.py',str(int(key[2:]))) if label=='side_fit' else ('side_check.py',key)
            subprocess.run([sys.executable,str(code/script),arg],env=clean,cwd=pkg,check=True,stdout=subprocess.DEVNULL)
            verify_table(ROOT/artifact.name,artifact)
        subprocess.run(['node',str(code/'test_viewer.cjs')],env=clean,cwd=pkg,check=True)
        print('scratch archive verification and view passed')
if __name__=='__main__':run()
