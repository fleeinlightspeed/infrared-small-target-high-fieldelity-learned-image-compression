"""Measure GRPO memory in an isolated, unsaved single-image update on CUDA."""
import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter
import zipfile
import zlib

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from base import HERE, Images, Model
from pack import Coder
from search_student import SearchStudent
from seq_grpo import Reward, collect, update
from seq_reinforce import prepare


MIB = 1024 ** 2


def timed():
    torch.cuda.synchronize()
    return perf_counter()


def benchmark(net, coder, data, weights, group):
    s, r, h = data
    student = SearchStudent().cuda()
    student.load_state_dict(weights)
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-5)
    torch.manual_seed(1729)
    torch.cuda.reset_peak_memory_stats()
    calls = 0
    seconds = 0.

    def bits(q):
        nonlocal calls, seconds
        start = timed()
        count = 8 * len(coder.encode(q, r))
        seconds += timed() - start
        calls += 1
        return count

    start = timed()
    records, rewards = collect(student, net, h, s, bits, Reward(), group, 32)
    middle = timed()
    collect_mib = torch.cuda.max_memory_allocated() / MIB
    update(student, optimizer, records, rewards, 2, .2)
    end = timed()
    lengths = torch.stack([d.choice.ne(0) for d in records]).sum(0)
    result = dict(group=group, max_steps=int(lengths.max()), edits=int(lengths.sum()),
                  packets=calls, packet_s=round(seconds, 3),
                  collect_s=round(middle-start, 3), replay_s=round(end-middle, 3),
                  total_s=round(end-start, 3), collect_peak_mib=round(collect_mib),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated()/MIB),
                  peak_reserved_mib=round(torch.cuda.max_memory_reserved()/MIB),
                  free_mib=round(torch.cuda.mem_get_info()[0]/MIB))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--groups', type=int, nargs='+', default=[8,16,32,64])
    p.add_argument('--name', default='000659.png')
    a = p.parse_args()
    if not torch.cuda.is_available():
        p.error('Requires CUDA')
    split = json.loads(Path('large/split.json').read_text())
    assert a.name in split['train']
    free, total = torch.cuda.mem_get_info()
    limit = min(.70, (free-4096*MIB)/total)
    if limit < .25:
        raise RuntimeError('Insufficient spare memory for an isolated measurement')
    torch.cuda.set_per_process_memory_fraction(limit)
    print(json.dumps(dict(name=a.name, device=torch.cuda.get_device_name(),
                          start_free_mib=round(free/MIB), limit_mib=round(total*limit/MIB))))
    model = Model('L')
    coder = Coder(model)
    db = Images()
    db.zip.close()
    db.zip = zipfile.ZipFile(HERE/'inputs/correction/train.zip')
    db.cores = json.loads(zlib.decompress((HERE/'inputs/correction/train_predictions.z').read_bytes()))
    data = prepare(model, db, a.name)
    weights = torch.load('large/student.pt', map_location='cpu', weights_only=True)
    for group in a.groups:
        gc.collect()
        torch.cuda.empty_cache()
        try:
            print(json.dumps(benchmark(model.net, coder, data, weights, group)), flush=True)
        except torch.cuda.OutOfMemoryError:
            print(json.dumps(dict(group=group, skipped='isolated memory cap')), flush=True)
            break


if __name__ == '__main__':
    main()
