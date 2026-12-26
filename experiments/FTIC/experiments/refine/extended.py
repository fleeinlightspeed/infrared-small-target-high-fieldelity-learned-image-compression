from balance import Balance
import importlib.util,sys
from search import HERE
spec=importlib.util.spec_from_file_location("packet_runner",HERE/"run.py")
run=importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
run.Search=Balance
if __name__=='__main__':
    tag=sys.argv[1]
    split='train' if tag=='pilotX' else 'test'
    run.run('Q',tag,split,8 if split=='train' else 0,16,16,.30,.002,0,0)
