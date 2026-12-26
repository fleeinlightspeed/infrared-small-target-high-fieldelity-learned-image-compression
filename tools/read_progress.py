"""Read-only status probe. Run on the experiment server inside an existing run directory."""
from pathlib import Path
import sys

JOBS = {
    'mainChunks': ('L100_gao','L100_naive','L100_li02','L100_li','Zlocal'),
    'jointRemain': ('TPair16','TLongZ','TPair32'),
    'gridSafe': ('L7',),
    'simple664': ('Aone_Sharp','Aone_Feed','Aone_Unit'),
    'five664': ('A5_gao',),
}

def inspect(path):
    jobs = path / 'tasks'
    runs = path / 'runs'
    if not jobs.is_dir() or not runs.is_dir():
        raise SystemExit('No task records at this path. No files were changed.')
    test = (path / 'inputs/test.txt').read_text().splitlines()
    if len(test) != 664 or len(set(test)) != 664:
        raise SystemExit('Unexpected split')
    for job, tags in JOBS.items():
        pid_file = jobs / (job + '.pid')
        rc_file = jobs / (job + '.rc')
        status = 'no exit record'
        if rc_file.exists():
            status = 'exit ' + (rc_file.read_text().strip() or 'unknown')
        elif pid_file.exists():
            pid = pid_file.read_text().strip()
            if pid.isdigit():
                try:
                    args = Path('/proc', pid, 'cmdline').read_bytes()
                    if (job + '.sh').encode() in args:
                        status = 'running'
                except OSError:
                    pass
        counts = []
        for tag in tags:
            folder = runs / tag / 'packets'
            limit = 32 if tag == 'L7' else 664
            wanted = 7 if tag == 'L7' else 1
            if not folder.is_dir():
                counts.append(tag + ' missing')
                continue
            stems = {Path(s).stem:0 for s in test[:limit]}
            for f in folder.glob('*_z*.json'):
                base = f.name.split('_z',1)[0]
                if base in stems:
                    stems[base] += 1
            counts.append(f'{tag} {sum(n==wanted for n in stems.values())}/{limit} images, {sum(stems.values())}/{limit*wanted} records')
        print(job, status, ' | '.join(counts))
    print('Counts only. Completed measurements require verified decoded packets and tables.')

if __name__ == '__main__':
    inspect(Path(sys.argv[1] if len(sys.argv)>1 else '.'))
