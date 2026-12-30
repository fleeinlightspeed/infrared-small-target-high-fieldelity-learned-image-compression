"""Re-use holdout contrasts at the same four frozen checkpoints."""
from report import ROOT,save_csv,read,load,vector,aligned
from factors import contrast
import csv,json
def run():
    check=read(ROOT/'reward_pair_D04_D06.json')
    assert check['differences']['linear_mix']==[1.0,0.] and set(check['differences'])=={'linear_mix','out'}
    assert check['updates']==1036 and check['batches']==518
    def p(a,s):
        cfg=read(ROOT/'runs'/a/s/'config.json')
        [job]=cfg['jobs']
        head=next(x for x in cfg['config'] if x['name']==job['policy'])
        return head['weights_sha256']
    mapping={'D04':'E01','D08':'CD08','D05':'CD05','D06':'CD06'}
    assert p('CD03','test')==check['initial']
    for name,other in mapping.items():assert p(name,'hold')==p(other,'test')
    table=[]
    for row in csv.DictReader((ROOT/'factor_reward_epoch.csv').open(encoding='utf-8-sig')):
        w={mapping[k]:v for k,v in json.loads(row['weights']).items()}
        r=contrast(w,'test')
        print(row['contrast'],'{value:+.4f} [{lo:+.4f},{hi:+.4f}]'.format(**r))
        table.append(dict(term=row['contrast'],hold=row['value'],**r))
    save_csv(ROOT/'factor_reward_epoch_test.csv',table)
if __name__=='__main__':run()
