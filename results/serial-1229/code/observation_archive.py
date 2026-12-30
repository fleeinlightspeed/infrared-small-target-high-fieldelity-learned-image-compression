"""Cross-check the historical 664-image observation runs and our matching dev cells."""
from report import ROOT,read,load,aligned,save_csv,compare,vector,ratio
from check_legacy import hashfile
from collections import defaultdict
def run():
    root=ROOT.parent/'reduced-followup/roi664'
    info=read(root/'config.json')
    raw=read(root/'rows.json')
    jobs={q['name']:q for q in info['jobs']}
    ref,sel=load('E01','test')
    by=defaultdict(list)
    for t in raw:by[t['method']].append(t)
    aligned(ref,by['L'],True)
    mapping={'O15':'S24_roi_one','O16':'S24_roi_ref','P10':'S24_roi_zero_proxy',
        'O17':'R2_roi_one','O18':'R2_roi_two','O19':'R2_roi_ref','P14':'R2_roi_zero_proxy',
        'P15':'R2_roi_zero_latent','P11':'R2_roi_zero_split','P09':'R4_roi_zero_scaled',
        'O01':'R4_roi_one_joint','O02':'R4_roi_one','O03':'R4_roi_two','O04':'R4_roi_three',
        'O05':'R4_roi_ref','O10':'R4_roi_four','O11B':'R4_roi_three_blocks'}
    groups={};certs=[]
    for k,z in mapping.items():
        if not z in by:continue
        q=ROOT/'runs'/k
        assert read(q/'historical.json')['reference']==z
        mine=read(q/'hold/config.json')['jobs'][0]
        diff=[key for key in jobs[z].keys()|mine.keys() if jobs[z].get(key)!=mine.get(key) and key!='name']
        assert not diff or diff==['stable_ties'], (k,diff)
        for key in ('weights_sha256','templates_sha256','world_weights_sha256'):
            opt=next(t for t in info['config'] if t['name']==jobs[z]['policy'])
            now=next(t for t in read(q/'hold/config.json')['config'] if t['name']==jobs[z]['policy'])
            assert opt[key]==now[key]
        g=by[z]
        aligned(ref,g)
        assert all(a['size']<=b['size'] for a,b in zip(g,ref))
        op=compare(ref,g)
        certs.append(dict(arm=k,name=z,config_delta=' '.join(diff),synth=vector(g,'reconstructions').mean(),**op))
        groups[k]=g
    save_csv(ROOT/'observations_archive_all.csv',certs)
    pairs=[]
    for x,y in [('O16','O15'),('O18','O17'),('O19','O18'),('O01','P09'),('O03','O02'),
                ('O04','O03'),('O10','O04'),('O05','O10'),('O11B','O03')]:
        d=compare(groups[y],groups[x])
        p=dict(arm=x,ref=y,**d)
        pairs.append(p)
        print(x,y,'{delta:+.4f} [{lo:+.4f},{hi:+.4f}] {win}/{tie}/{loss}, same {identical}'.format(**d))
    save_csv(ROOT/'observation_archive_pairs.csv',pairs)
if __name__=='__main__':run()

