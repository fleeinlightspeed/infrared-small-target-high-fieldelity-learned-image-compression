"""Drop the initial residual model and use the original q-y impulse projection."""
import sys
import torch
import reduced_roi
import reduced_dynamic
import evaluate as ev
def main():
    assert '--predictor' not in sys.argv and '--split' not in sys.argv
    prepare=ev.prepare
    roi=reduced_roi.encode_roi
    def config(a):
        m,p=prepare(a)
        import json
        jobs=json.loads(p.read_text())
        j=jobs[0]
        assert j['observation']=='zero'
        j.pop('predictor');j.pop('sha256')
        j['estimate']='q_minus_y_impulse'
        ev.dump(p,jobs)
        f=ev.OUT/'condition.json'
        settings=json.loads(f.read_text())
        settings['suite']=ev.digest(p)
        settings['estimate']=j['estimate']
        settings['code']['direct_error.py']=ev.digest(__file__)
        ev.dump(f,settings)
        return m,p
    def wrapped(*args,job,predictor=None,refiner=None):
        assert predictor is None and job['estimate']=='q_minus_y_impulse'
        return roi(*args,job=job,predictor=lambda scene,maps: reduced_dynamic.quantization_error(scene.state,maps),refiner=refiner)
    reduced_roi.encode_roi=wrapped
    ev.prepare=config
    ev.run()
if __name__=='__main__':main()

