"""Continue the 647-image pilot from its epoch-30 student. Run from project root."""
import json
import random
import zipfile
import zlib
from pathlib import Path
import torch
from distill_pilot import (Images, Model, SearchStudent, Balance, Coder, HERE, DEVICE,
                           ftic_state, label_actions, evaluate, distillation_loss)


def main():
    prior, out = Path('large'), Path('continue100')
    split = json.loads((prior/'split.json').read_text())
    seed, train, val = split['seed'], split['train'], split['val']
    test = (HERE/'inputs/test.txt').read_text().splitlines()
    assert len(train) == 647 and len(val) == 16
    assert not set(train) & set(val) and not set(train+val) & set(test)
    out.mkdir(exist_ok=False)
    (out/'split.json').write_text(json.dumps(split))
    torch.manual_seed(seed)
    random.seed(seed)
    db, model = Images(), Model('L')
    db.zip.close()
    db.zip = zipfile.ZipFile(HERE/'inputs/correction/train.zip')
    db.cores = json.loads(zlib.decompress((HERE/'inputs/correction/train_predictions.z').read_bytes()))
    coder = Coder(model)
    net = SearchStudent().to(DEVICE)
    net.load_state_dict(torch.load(prior/'student.pt', map_location=DEVICE, weights_only=True))
    data = []
    labels = {}
    for name in train:
        x, core, box = db.read([name])
        state, _ = ftic_state(model, x, core, box)
        teacher = Balance(model.net, x, box, core.bool(), coder.tmp)
        ids, steps, values = label_actions(teacher, state, chunk=16)
        labels[name] = [t.cpu() for t in (ids, steps, *values)]
        data.append((state, (ids, steps, values)))
        if len(data)%50 == 0:
            print('labeled',len(data),flush=True)
    torch.save(labels, out/'labels.pt')
    print('total actions',sum(x[0].numel() for x in labels.values()),flush=True)
    names = {id(row): name for row, name in zip(data, train)}
    for _ in range(30):
        random.shuffle(data)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    history = json.loads((prior/'loss.json').read_text())
    assert len(history)==30
    for epoch in range(31,101):
        net.train()
        random.shuffle(data)
        total = 0.
        for state, (ids, steps, values) in data:
            opt.zero_grad(set_to_none=True)
            loss = distillation_loss(net(state), ids, steps, values)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            total += loss.item()
        history.append(total/len(data))
        print('epoch',epoch,'loss',history[-1],flush=True)
        if epoch%10 == 0:
            torch.save(net.state_dict(), out/f'student{epoch}.pt')
            torch.save(dict(epoch=epoch, optimizer=opt.state_dict(), random=random.getstate(),
                            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                            order=[names[id(row)] for row in data]),
                       out/f'optimizer{epoch}.pt')
            (out/'loss.json').write_text(json.dumps(history))
            net.eval()
            evaluate(model, coder, net, db, val, out/f'val_predicted_{epoch}', True)
    for epoch in range(40,101,10):
        net.load_state_dict(torch.load(out/f'student{epoch}.pt', map_location=DEVICE, weights_only=True))
        evaluate(model, coder, net, Images(), test[:32], out/f'test32_{epoch}')
    torch.save(net.state_dict(), out/'student.pt')
    from distill_check import check
    check(out)
    print('DONE',flush=True)


if __name__ == '__main__':
    main()
