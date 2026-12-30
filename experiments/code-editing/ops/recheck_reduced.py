"""Rebuild the released tables on CPU using archived outputs only."""
import argparse
import contextlib
import csv
import io
import json
import math
import os
from pathlib import Path
import tempfile

# These small reductions are much faster with a single BLAS thread.
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

from analyze_reduced import analyze
from analyze_reduced_allocation import compare as allocation
from analyze_reduced_coverage import analyze as coverage
from audit_reduced_s24 import run as changed_s24
from compare_reduced_traces import compare as trace
from fit_reduced_sparse import fit as sparse
from select_reduced_roi import select
from select_reduced_match import select as select_match
from report_reduced_current import report
from prepare_reduced_stable import prepare as stabilize
from verify_reduced_roundoff import verify as roundoff
from verify_reduced_area import verify as area
from verify_reduced_extra import verify as extra
from verify_reduced_followup import verify as followup
from verify_reduced_profile import verify as profile
from verify_reduced_roi import verify as roi
from verify_reduced_sources import verify as sources


def compare_file(new,original):
    """Allow roundoff differences between BLAS libraries, never on identifiers."""
    if new.read_bytes()==original.read_bytes():
        return
    if new.suffix=='.json':
        assert json.loads(new.read_text())==json.loads(original.read_text()),original
        return
    assert new.suffix=='.csv',original
    with new.open(encoding='utf-8-sig',newline='') as a, original.open(encoding='utf-8-sig',newline='') as b:
        for i,(r,s) in enumerate(zip(csv.reader(a),csv.reader(b),strict=True),1):
            if r==s:
                continue
            for j,(x,y) in enumerate(zip(r,s,strict=True),1):
                if x!=y:
                    assert any(ch in x for ch in '.eE'),(original,i,j,x,y)
                    assert math.isclose(float(x),float(y),rel_tol=1.e-9,abs_tol=1.e-10),(original,i,j,x,y)


def recheck(results,work,*,history=False,primary_only=False):
    code=Path(__file__).resolve().parents[1]
    a,d=results/'reduced-1228',results/'reduced-followup'
    verified=sources(code,results)
    assert verified==json.loads((d/'sources.json').read_text())
    print('Split and source references:',verified['split'],verified['matched_source_references'])
    def confirm(name,fn,source):
        dest=work/name
        dest.mkdir()
        progress=io.StringIO()
        try:
            with contextlib.redirect_stdout(progress):
                fn(dest)
        except Exception:
            print(progress.getvalue())
            raise
        entries=list(dest.glob('*'))
        assert entries
        for p in entries:
            compare_file(p,source/p.name)
        print(name, 'matched',len(entries),'tables or records')
    confirm('selection',lambda dst:select(d/'roihold',d/'roival',dst),d/'roichoice')
    confirm('roi',lambda dst:roi(d/'roi664',d/'roichoice',a/'test664',dst),d/'roi-analysis')
    confirm('sparse-selection',lambda dst:sparse(d,dst),d/'sparsechoice')
    confirm('sparse',lambda dst:roi(d/'sparse664',d/'sparsechoice',d/'roi664',dst),d/'sparse-analysis')
    confirm('stable-choices',lambda dst:stabilize(d,dst),d/'stablechoice')
    confirm('stable',lambda dst:roi(d/'stable664',d/'stablechoice',d/'roi664',dst),d/'stable-analysis')
    confirm('allocation',lambda dst:allocation(d,dst),d)
    confirm('roundoff',lambda dst:roundoff(d,dst),d/'roundoff-analysis')
    if primary_only:
        print('Primary scope: excludes the supplementary match and timing runs')
    else:
        confirm('extra-selection',lambda dst:select_match(d,dst),d/'matchchoice')
        if json.loads((d/'matchchoice/selection.json').read_text())['run_test']:
            confirm('extra',lambda dst:roi(d/'match664',d/'matchchoice',d/'roi664',dst),d/'match-analysis')
        profile(results,roi=True)
    confirm('current',lambda dst:report(d,dst,primary_only=primary_only),d)
    if history:
        historical(a,d,confirm)
    print('All checks passed. Raw file auditing requires the private FLX1 archive.')


def historical(a,d,confirm):
    profile(d.parent)
    confirm('first',lambda dst:analyze(a/'test664',dst),a)
    def second(dst):
        followup(d/'follow664',a/'test664',dst)
        coverage(d/'follow664',dst)
        trace(a/'trace64',d/'jointtrace',dst/'trace-comparison.csv')
    confirm('followup',second,d)
    confirm('gain',lambda dst:extra(d/'gain664',d/'follow664',dst,d/'gainchoice'),d/'gain-analysis')
    confirm('area',lambda dst:area(d/'area664',d/'follow664',dst),d/'area')
    confirm('s24',lambda dst:changed_s24(d/'follow664',dst,d/'s24check/energies.csv'),d/'s24check')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--history',action='store_true',help='Also reproduce the earlier experiments.')
    p.add_argument('--out',type=Path,help='Keep rebuilt tables in a new directory.')
    p.add_argument('--primary-only',action='store_true',help='Exclude supplementary match and timing runs.')
    a=p.parse_args()
    if a.out:
        a.out.mkdir(parents=True,exist_ok=False)
        recheck(a.results,a.out,history=a.history,primary_only=a.primary_only)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            recheck(a.results,Path(tmp),history=a.history,primary_only=a.primary_only)
