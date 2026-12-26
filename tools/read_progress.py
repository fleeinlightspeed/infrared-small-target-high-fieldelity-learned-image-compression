"""Read only experiment status. Pass an existing server run directory or use the current one."""
from pathlib import Path
import re
import sys

JOBS = {
    'mainChunks': ('L100_gao', 'L100_naive', 'L100_li02', 'L100_li', 'Zlocal'),
    'jointRemain': ('TPair16', 'TLongZ', 'TPair32'),
    'gridSafe': ('L7',),
    'simple664': ('Aone_Sharp', 'Aone_Feed', 'Aone_Unit'),
    'five664': ('A5_gao',),
    'fold664': (), 'fastNative': (),
    'joint664': ('TMix',),
    'poolL': (), 'pool664': (), 'indices664': (), 'bothMain': (), 'bothJoint': (),
    'prefixProbe': (), 'prefixRun': (), 'fastTiming': (),
}


def status(tasks, job):
    rc = tasks / (job + '.rc')
    pid_file = tasks / (job + '.pid')
    if rc.is_file():
        value = rc.read_text().strip()
        return 'exit ' + (value if value.isdigit() else 'unknown')
    if pid_file.is_file():
        pid = pid_file.read_text().strip()
        if pid.isdigit():
            try:
                argv = Path('/proc', pid, 'cmdline').read_bytes().split(b'\0')
                if any(arg.rsplit(b'/', 1)[-1] == (job + '.sh').encode() for arg in argv):
                    return 'running'
            except OSError:
                pass
    return 'no confirmed process or exit record'


def packet_count(runs, tag, ids):
    folder = runs / tag / 'packets'
    if not folder.is_dir():
        return tag + ' missing'
    grid = tag == 'L7'
    names = ids[:32] if grid else ids
    expect = set(range(-3, 4)) if grid else {0}
    seen = {k: set() for k in names}
    for f in folder.glob('*_z*.json'):
        base, _, value = f.stem.rpartition('_z')
        if base in seen and re.fullmatch(r'[+-]?\d+', value) and int(value) in expect:
            seen[base].add(int(value))
    n = len(names)
    complete = sum(z == expect for z in seen.values())
    items = sum(map(len, seen.values()))
    return f'{tag} {complete}/{n} images, {items}/{n * len(expect)} records'


def log_count(log):
    if not log.is_file():
        return ''
    with log.open('rb') as fp:
        fp.seek(max(0, fp.seek(0, 2) - 32768))
        latest = re.findall(rb'(?m)^reviewed (\d+) (\d+) ', fp.read())
    if not latest:
        return ''
    done, total = latest[-1]
    return f'reviewed {int(done)}/{int(total)}'


def inspect(path):
    tasks = path / 'tasks'
    runs = path / 'runs'
    if not tasks.is_dir() or not runs.is_dir():
        raise SystemExit('No task records at this path. No files were changed.')
    names = [Path(s).stem for s in (path / 'inputs/test.txt').read_text().splitlines()]
    if len(names) != 664 or len(set(names)) != 664:
        raise SystemExit('Unexpected split')
    for job, tags in JOBS.items():
        if not any((tasks / (job + ext)).is_file() for ext in ('.sh', '.pid', '.rc')):
            continue
        counts = [packet_count(runs, tag, names) for tag in tags]
        if job == 'fold664':
            expected = set(names)
            for stage, base, kinds in [
                ('encoded', runs / 'extraA', ['fold_test', 'fold_matched']),
                ('evaluated', path / 'tables/residual664', ['fold_ordinary', 'fold_matched']),
            ]:
                done = expected.intersection(*({f.stem for f in (base / k).glob('*.json')} for k in kinds))
                counts.append(f'{stage} {len(done)}/664')
        if job == 'fastNative':
            native = {Path(n).stem for n in (path / 'inputs/native/test.txt').read_text().splitlines()}
            saved = {p.parent.name for p in (runs / 'fastNative').glob('*/frames.json')}
            verified = {p.stem for p in (path / 'tables/fastNative201/measures').glob('*.json')}
            counts.append(f'encoded {len(saved & native)}/{len(native)}')
            counts.append(f'evaluated {len(verified & native)}/{len(native)}')
        reviewed = log_count(runs / (job + '.log'))
        if reviewed:
            counts.append(reviewed)
        print(job, status(tasks, job), ' | '.join(counts))
    print('Counts only. Check decoded files, exit codes and final tables separately.')


if __name__ == '__main__':
    inspect(Path(sys.argv[1] if len(sys.argv) > 1 else '.'))
