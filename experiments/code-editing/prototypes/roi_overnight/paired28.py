"""Paired control. Replay the M corpus from its collector's trainable weights.

W has no visits of its own, and is never used as the next M collector.
Everything except the starting actor weights is matched to M, including the
optimizer reset, schedule, visit draws, minibatching and fresh STOP fit.
"""
import argparse
from shared28 import fix_precision
from protocol28 import ARMS,round_dir


def run(stage,i):
    ARMS['W']='paired starting-weight control on M data'
    if stage=='action':
        import actor28
        actor28.run('M',i,paired_output=round_dir('W',i))
    elif stage=='select':
        import select28
        select28.run('W',i)
    elif stage=='test':
        import test28
        test28.run('W',i)
    else:
        raise ValueError(stage)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('action','select','test'))
    p.add_argument('round',type=int)
    a=p.parse_args()
    run(a.stage,a.round)
