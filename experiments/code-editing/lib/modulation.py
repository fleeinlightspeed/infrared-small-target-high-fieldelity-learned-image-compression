"""L's encoder and synthesis. Teacher is used only for precomputing target errors."""
from sft import analyze, synthesize, augment as add_sft

def augment(net,g):
    assert g in ('D','N','O')
    add_sft(net,'D')
