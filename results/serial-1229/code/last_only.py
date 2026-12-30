"""Only replace cross-block checkpoint choice. Preserve normal quality and byte checks."""
import json,sys
import reduced_roi
import evaluate as ev
def last(points,base,reserve):
    assert points
    return points[-1]
def main():
    old=ev.prepare
    def prepare(a):
        assert a.observation=='initial' and a.no_delta and a.refresh in (None,[2]) and a.split=='hold'
        cfg,suite=old(a)
        file=ev.OUT/'condition.json'
        settings=json.loads(file.read_text())
        settings['checkpoint']='last_proposal'
        settings['code']['last_only.py']=ev.digest(__file__)
        ev.dump(file,settings)
        return cfg,suite
    ev.prepare=prepare
    reduced_roi.checkpoint=last
    ev.run()
if __name__=='__main__':main()
