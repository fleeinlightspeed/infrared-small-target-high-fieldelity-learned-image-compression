"""Repeat 100-step experiments, with and without cached constant attention masks."""
from paired import *
from replay_cuda import cache_attention
import sys
def test(cache):
    assert DEVICE=='cuda'
    if cache:
        init=Model.__init__
        def wrap(self,*args,**kwargs):
            init(self,*args,**kwargs)
            cache_attention(self)
        Model.__init__=wrap
    study('L',0,1,100,'Cache100'if cache else 'Repeat100',['gao','naive','li02','li'],'1,5,10,25,50,75,100',40.,'pred')
if __name__=='__main__':test(sys.argv[1]=='cache')
