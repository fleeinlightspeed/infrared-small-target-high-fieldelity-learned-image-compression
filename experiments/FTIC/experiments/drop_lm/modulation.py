"""Reuse D's four-level SFT or I's two-level prompt architecture unchanged."""
import sft, prompt

def augment(net,g):
    assert g in ('L','M')
    if g=='L':
        sft.augment(net,'D')
    else:
        prompt.augment(net,'I')

def analyze(net,x,roi):
    return (sft if hasattr(net,'sft') else prompt).analyze(net,x,roi)

def synthesize(net,yhat,zhat):
    return (sft if hasattr(net,'sft') else prompt).synthesize(net,yhat,zhat)
