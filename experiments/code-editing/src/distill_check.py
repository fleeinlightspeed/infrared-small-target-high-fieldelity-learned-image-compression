"""Check selected actions individually on pilot holdout images, without GT."""
import json
import sys
import zlib
import zipfile
from pathlib import Path
import torch
from base import HERE, DEVICE, Images, Model
from pack import Coder
from balance import Balance
from search_student import SearchStudent, ftic_state, select_symbols


@torch.no_grad()
def check(out):
    net = SearchStudent().to(DEVICE).eval()
    net.load_state_dict(torch.load(out/'student.pt', weights_only=True, map_location=DEVICE))
    db = Images()
    db.zip.close()
    db.zip = zipfile.ZipFile(HERE/'inputs/correction/train.zip')
    db.cores = json.loads(zlib.decompress((HERE/'inputs/correction/train_predictions.z').read_bytes()))
    model = Model('L')
    coder = Coder(model)
    rows = []
    for name in json.loads((out/'split.json').read_text())['val']:
        x, core, box = db.read([name])
        state, _ = ftic_state(model, x, core, box)
        pred = net(state)
        q = state.q
        edits = select_symbols(state, pred) - q
        idx = edits.flatten().nonzero().flatten()
        if not len(idx):
            continue
        t = Balance(model.net, x, box, core.bool(), coder.tmp)
        moves = q.repeat(len(idx), 1, 1, 1)
        moves.flatten(1)[torch.arange(len(idx),device=DEVICE),idx] += edits.flatten()[idx]
        results = [t.measure(group) for group in torch.cat([q,q+edits,moves]).split(4)]
        d,b,r,_ = [torch.cat(v) for v in zip(*results)]
        gain = d[0]-d+.002*(b[0]-b)
        act = idx+(edits.flatten()[idx]>0).long()*q.numel()
        rows.append(dict(name=name, gain=gain[2:].tolist(), joint=float(gain[1]),
                         predicted=pred.gain.flatten()[act].tolist(),
                         bits=(r[2:]-r[0]).tolist(), estimated=pred.bits.flatten()[act].tolist()))
    (out/'individual.json').write_text(json.dumps(rows,indent=2))
    print('edited images',len(rows))


if __name__ == '__main__':
    check(Path(sys.argv[1]))
