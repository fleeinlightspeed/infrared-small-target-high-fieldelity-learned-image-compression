"""Evaluate an existing checkpoint on the original validation or exploratory split."""
import argparse
import json
from pathlib import Path
import sys
import zipfile
import zlib

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from base import DEVICE, HERE, Images, Model
from search_student import SearchStudent
from seq_reinforce import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--split', choices=('val16', 'test32'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.run/'config.json').read_text())
    split = json.loads((args.run/'split.json').read_text())
    if not 1 <= args.epoch <= config['epochs']:
        parser.error('Epoch outside the recorded run')
    test = args.split == 'test32'
    test_names = (HERE/'inputs/test.txt').read_text().splitlines()[:32]
    names = test_names if test else split['val']
    assert len(split['train']) == 647 and len(split['val']) == 16
    assert len(set(split['train'] + split['val'] + test_names)) == 695
    output = args.out / (args.split + '.json')
    if output.exists():
        parser.error(f'{output} already exists')
    student = SearchStudent().to(DEVICE)
    weights = args.run / f'epoch{args.epoch}.pt'
    student.load_state_dict(torch.load(weights, map_location=DEVICE, weights_only=True))
    db = Images()
    if not test:
        db.zip.close()
        db.zip = zipfile.ZipFile(HERE/'inputs/correction/train.zip')
        pred = (HERE/'inputs/correction/train_predictions.z').read_bytes()
        db.cores = json.loads(zlib.decompress(pred))
    model = Model('L')
    args.out.mkdir(exist_ok=True)
    print(f'Evaluating {weights} on {args.split}', flush=True)
    evaluate(model, {'grpo': student}, db, names, args.out, test, config['max_steps'])
    print(f'Saved {output}', flush=True)


if __name__ == '__main__':
    main()
