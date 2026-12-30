"""Use the original ROI model API with the common standalone evaluator."""
import os,sys,argparse
from pathlib import Path
from standalone import run_external,one_packet,DEVICE
P=Path(os.environ['RP'])
sys.path.insert(0,str(P/'roi_markov'))
import markov
from markov import Inputs

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=32)
    parser.add_argument('--split',choices=['hold','val'],default='hold')
    parser.add_argument('--first',action='store_true')
    parser.add_argument('--local',action='store_true')
    a=parser.parse_args()
    if a.first:
        from policy import ROIPolicy
        from standalone import load_state
        policy=load_state(a.weights,ROIPolicy(allow_outside=not a.local))
    else:
        assert not a.local
        policy=markov.from_checkpoint(a.weights,DEVICE)
    def method(model,coder,scene):
        s=scene.state
        q,moves=policy.rollout(Inputs(s.image,s.core,s.y,s.q,s.mu,s.sigma),a.steps)
        return one_packet(scene,q,dict(passes=len(moves),decisions=len(moves),planned=int((q!=s.q).sum())))
    modules=[sys.modules[k].__file__ for k in ('markov','joint','policy','hint','hints','halt','aligned') if k in sys.modules]
    run_external(method,vars(a),a.split,files=[__file__,a.weights,*modules])
if __name__=='__main__':main()

