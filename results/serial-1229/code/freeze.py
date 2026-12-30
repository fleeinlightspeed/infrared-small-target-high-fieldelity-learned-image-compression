"""Freeze an already-run arm before its first additional test-set invocation."""
import json,hashlib,sys,shlex
from report import ROOT,read
from datetime import datetime,timezone
def freeze(source,target):
    root=ROOT/'runs'/source
    def digest(data):
        return hashlib.sha256((json.dumps(data,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode()).hexdigest()
    manifest=read(root/'manifest.json')
    suite=read(root/'suite.json')
    assert len(suite)==1 and suite[0]['name']==source
    settings=read(root/'condition.json')
    assert (digest(manifest),digest(suite))==(settings['manifest'],settings['suite'])
    suite[0]['name']=target
    lock=digest(manifest)+':'+digest(suite)
    args=[]
    for k,v in settings.items():
        if k not in ('split','lock','name','code','manifest','suite') and v is not None and v is not False:
            args.append('--'+k.replace('_','-'))
            if type(v)==list: args.extend(map(str,v))
            elif v is not True: args.append(str(v))
    args.extend(['--split','test','--lock',lock])
    record=dict(source=source,arm=target,date=datetime.now(timezone.utc).isoformat(),
                manifest=manifest,jobs=suite,lock=lock,source_code=settings['code'],args=shlex.join(args))
    with (ROOT/'assets'/(target+'-frozen.json')).open('x') as f:
        json.dump(record,f,indent=1)
    print(source,'=>',target,lock[:9],lock[-9:])
if __name__=='__main__':
    freeze(*sys.argv[1:])

