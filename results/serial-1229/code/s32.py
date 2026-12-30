"""Switch the original measured one-pass S24 job to 32; no end-point scheduling changes."""
import json
import evaluate as ev
original=ev.prepare
def s32(a):
    assert a.policy=='S24' and a.split=='hold' and a.observation=='measured' and not a.periods
    cfg,p=original(a)
    data=json.loads(p.read_text())
    assert len(data)==1 and 'periods' not in data[0] and 'steps' not in data[0]
    data[0]['steps']=32
    ev.dump(p,data)
    receipt=ev.OUT/'condition.json'
    m=json.loads(receipt.read_text())
    m.update(steps=32,suite=ev.digest(p))
    m['code']['s32.py']=ev.digest(__file__)
    ev.dump(receipt,m)
    return cfg,p
if __name__=='__main__':
    ev.prepare=s32
    ev.run()
