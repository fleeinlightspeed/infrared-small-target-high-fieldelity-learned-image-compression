"""One frozen-candidate residual diagnostic. No proposal search, coding or fitting."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F
import z_pilot_collect as src
from base import wire
from search_student import State
from dynamic_codec import Scene
from dynamic_geometry import local_templates
from dynamic_spatial import image_features, patches
from action_bank import gather
from template_world import distortion

DEVICE = src.DEVICE
K = 144


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(data, path):
    tmp = path.with_suffix('.part')
    torch.save(data, tmp)
    os.replace(tmp, path)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def frame(model, x, core, box):
    # The original hyperprior used exactly r + medians after round trip.
    # Construct this tensor directly so that there is no need for any entropy stream.
    y, z = model.enc(x, box)
    q, r = y.round(), z.round()
    h = wire.hyper_features(model.net, (r+model.med).contiguous())
    mu, sd, corr = model.net.tca(h, q)
    state = State(y, q, mu, sd, x, core, box)
    return Scene(b'', state, r, h, corr, 1., 0.)


def actions(net, state, row, grad):
    # Rebuild features only. Never sort, replace or flip a signed action.
    ids, d = row['keys'].to(DEVICE).unbind(-1)
    ids, d = ids.contiguous(), d.to(state.q).contiguous()
    assert len(ids)==K and row['valid'].all() and (d.abs()==1).all()
    q, y, mu, sd = state.q, state.y, state.mu, state.sigma
    count = q.ne(0).sum((2,3),keepdim=True)
    near = F.max_pool2d(F.max_pool2d(state.box.float(),16),3,1,1).bool()
    iq, im, scale = [gather(v,ids) for v in (q, mu, sd)]
    cnt = gather(count.expand_as(q),ids)
    bits = -net._likelihood(q,sd,mu).clamp_min(1/65536).log2()
    before = gather(bits,ids)
    after = -net._likelihood(iq+d,scale,im).clamp_min(1/65536).log2()
    inactive = gather(bits.sum((2,3),keepdim=True).expand_as(q),ids)
    dr = torch.where((cnt==1)&(iq+d==0)&(iq!=0),-inactive,after-before)
    dr = torch.where(cnt==0,dr+inactive,dr)
    feat = torch.stack([gather(grad,ids)*-d,(gather(y,ids)-iq)*d,iq*d,(iq-im)*d,scale,cnt,
                       before,dr,gather(near.expand_as(q),ids).float(),d,
                       (torch.arange(K,device=q.device)>=src.DIRECT).float()],1)
    return dict(ids=ids[None], delta=d[None], valid=row['valid'].to(DEVICE)[None], feature=feat[None])


def components(support, act, header, templates, lum):
    maps, std, model = templates
    e, embedded = local_templates(support,act,header,maps,std,16)
    return model(support,embedded,e,image_features(lum,support),
                 patches(support,act,e,maps,16))


def compute(support, comp, act, initial, area, bits, spent, remaining):
    table = distortion(support, comp)
    table.update(act, initial=initial, area=area, base_rate=bits[:,None])
    obs = src.observe(table,torch.arange(K,device=DEVICE))
    st = src.begin(obs)._replace(spent=spent[:,None])
    x = src.current_features(obs, st, src.static_features(obs), remaining)[0,0]
    delta = st.change[0,0].T
    linear = table['linear'][0,:3].T
    diagonal = table['gram'][0,:3].diagonal(dim1=1,dim2=2).T
    # Independent weighted dot product check, including uncertainty and global term.
    weights = (support.mask*support.error.new_tensor([.8,.18,.02])[None,:,None]).sum(1)
    direct = ((2*support.error[:,None]+comp[0])*comp[0]*weights[:,None]).sum(-1)[0]
    direct += src.weighted(comp[1][0].T)
    direct += .002*comp[3][0]
    gain = -src.weighted(delta)-.002*delta[:,3]
    torch.testing.assert_close(-direct,gain,rtol=2.e-5,atol=.002)
    return dict(x=x,linear=linear,diagonal=diagonal,gain=gain,delta=delta,
                initial=initial[0],projection_error=(gain+direct).abs().amax())


def cpu(v):
    return v.detach().contiguous().cpu()


def run_image(raw, model, db, templates, proxy, refiner, parent_dir, calls, precheck):
    name = raw['name']
    image,core,box = db.read([name])
    scene = frame(model,image,core,box)
    net = model.net
    q = scene.state.q.clone().contiguous()
    anchor = (scene.state.q,scene.corr,proxy(scene,templates[0]))
    lum = src.luma(image)
    masks = src.regions(scene.state)
    area = masks.sum((2,3))
    bits0 = src.bit_count(net,scene.state)
    last = last_obj = 0.
    seen, records = {}, []
    max_x, max_rule = 0., 0.
    max_cols = torch.zeros(28)
    base_dist = None
    max_parent_diff = 0.
    for t,row in enumerate(raw['rows']):
        assert row['step']==t and row['last']==last and row['truth'].shape==(K,3)
        mu,sd,corr = net.tca(scene.h,q)
        state = scene.state._replace(q=q,mu=mu,sigma=sd)
        is_base = torch.equal(q,scene.state.q)
        if is_base:
            estimate = anchor[2]
        else:
            estimate,var = refiner(anchor,scene,lum,q,corr,templates)
        initial = (masks*estimate[:,None].square()).sum((2,3))
        if not is_base:
            initial[:,3]=(estimate.square()+var).sum()
        grad = src.convolutional_gradient(estimate,masks,templates[0])
        act = actions(net,state,row,grad)
        header = src.block_header(q,act['ids'][0],act['delta'][0])[None]
        support = src.pad_support([src.pack_support(estimate,masks)])
        comp = components(support,act,header,templates,(lum+estimate).clamp(0,255))
        bits = src.bit_count(net,state)
        spent = bits-bits0
        a = compute(support,comp,act,initial,area,bits,spent,16-t)
        previous_price = 0. if is_base else src.price(spent)
        candidate_price = src.price(spent+comp[4][0])
        price_gain = previous_price - candidate_price
        rule = -a['gain'] + candidate_price - previous_price
        dx = (a['x'].cpu()-row['x']).abs().amax(0)
        max_cols = torch.maximum(max_cols,dx)
        diff_x = float(dx.max())
        diff_rule = float((rule.cpu()-row['rule']).abs().max())
        max_x,max_rule = max(max_x,diff_x),max(max_rule,diff_rule)
        # Column 15 scales a log10 difference by 1000. A single FP32 ULP
        # in the log near 5 amounts to 0.000477 in this column.
        bound = torch.full((28,),.0002)
        bound[15] = .001
        assert (dx < bound).all() and diff_rule < .002, (name,t,'A mismatch',dx.tolist(),diff_rule)
        if not precheck:
            q_id = src.sha(q.contiguous().cpu().numpy().tobytes())
            fresh = q_id not in seen
            if fresh:
                path = parent_dir / (Path(name).stem+'-'+q_id+'.pt')
                if path.exists():
                    true_err = load(path).to(DEVICE)
                else:
                    rec = net.g_s(q+.5*corr.tanh()).clamp(0.,1.)
                    true_err = src.luma(rec)-lum
                    # Private, server-only checkpoint for an interrupted run.
                    save(cpu(true_err),path)
                seen[q_id] = true_err
            actual = seen[q_id]
            energy = (masks*actual[:,None].square()).sum((2,3))
            roi = ((masks[:,0]*.8+masks[:,1]*.18+masks[:,2]*.02)*actual.square()).sum()
            if t==0:
                base_dist = (roi,energy[0,3])
                assert abs(float(roi)-raw['base_roi']) < .01
            measured_parent = float((roi-base_dist[0])+.002*(energy[0,3]-base_dist[1]))
            max_parent_diff = max(max_parent_diff, abs(measured_parent-last_obj))
            assert abs(measured_parent-last_obj)<.15, (name,t,measured_parent,last_obj)
            actual_support = src.pad_support([src.pack_support(actual,masks)])
            assert torch.equal(actual_support.pixel,support.pixel)
            assert torch.equal(actual_support.mask,support.mask)
            b = compute(actual_support,comp,act,energy,area,bits,spent,16-t)
            grad_real = src.convolutional_gradient(actual,masks,templates[0])
            updated = dict(act)
            updated['feature'] = act['feature'].clone()
            updated['feature'][0,:,0] = -act['delta'][0]*gather(grad_real,act['ids'][0])
            new_response = components(actual_support,updated,header,templates,(lum+actual).clamp(0,255))[0]
            # Recalibrate only the signed image response. Everything else stays frozen.
            c = compute(actual_support,(new_response,*comp[1:]),act,energy,area,bits,spent,16-t)
            assert torch.equal(a['diagonal'],b['diagonal'])
            assert torch.equal(a['delta'][:,3],c['delta'][:,3])
            assert torch.equal(b['initial'],c['initial'])
            for item in (b,c):
                same_cols = [*range(10),11,19,21,22,23,24,27]
                assert torch.equal(item['x'][:,same_cols],a['x'][:,same_cols])
            record = dict(step=t+1,parent=q_id,fresh=fresh,keys=row['keys'],parent_obj=last_obj,
                replay_obj=measured_parent,price_gain=cpu(price_gain),full=cpu(a['delta'][:,3]),
                noise=cpu(comp[1][0].T),max_x=diff_x,max_rule=diff_rule)
            for k in ('linear','diagonal','gain','initial','x','projection_error'):
                record[k]=cpu(torch.stack([v[k] for v in (a,b,c)]))
            records.append(record)
        if row['choice']>=0:
            choice = row['choice']
            index,direction = row['zkeys'][choice].tolist()
            q.flatten()[index]+=direction
            last,last_obj,_ = row['zval'][choice].tolist()
    print(name,'A feature/rule deviations',max_x,max_rule,
          'columns >2e-5',{i:float(v) for i,v in enumerate(max_cols) if v>2.e-5},'parents',len(seen),
          'syntheses so far',len(calls),'max parent deviation',max_parent_diff,flush=True)
    return dict(name=name,rows=records,distinct=len(seen))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    a = p.parse_args()
    assert __debug__ and DEVICE=='cuda'
    raw = a.pilot/'raw'
    assert digest(raw/'plan.json')=='1a97ceba623fd0b451e816bd3f820849ae7b5fda4ae4844e37bd149034a01f07'
    assert digest(a.pilot/'fit/digests.json')=='85fdb7c3b5d8c83105f8b03c58e916310e876b20a9731c70d0526d43712f2c85'
    plan = json.loads((raw/'plan.json').read_text())
    hashes = json.loads((a.pilot/'fit/digests.json').read_text())
    assert plan['gpu']==torch.cuda.get_device_name() and plan['torch']==str(torch.__version__)
    assert not plan['full_cap'] and digest(a.config)==plan['config_sha']
    assert digest(Path(src.__file__))==plan['code_sha']
    checked = dict(plan['files'])
    checked.update({'template_world.py':'4b13920acb50d3470153d01770b42f9dee6eb649ed99ba96f529bdbac468e009',
        'impulse.py':'4e2277fc7f5fabdfe4dd4da9d0373a936933a9716d74e68e33e553cd3b4e80db',
        'dynamic_geometry.py':'faddcb5c249a2468dffaeafde46c6418c7bb4051815bcb11731cfd0412210e6d',
        'edit_world.py':'96f2634726cb11d96503ff9596732c4868cf5040e54c5dfcb0233c5ce69bb4b3'})
    for file,sha in checked.items():
        assert digest(src.HERE/'src'/file)==sha,file
    job = src.init_jobs()[False]
    assert digest(Path(job['predictor']))==plan['predictor']
    assert digest(Path(job['refiner']))==plan['refiner']
    dest = a.dest
    protocol = dest/'PROTOCOL.md'
    assert digest(protocol)=='55d100b9dc7d4127d1fa604f27415decd34f05305373289904be8f10cd67eb16'
    assert not (dest/'observations/plan.json').exists()
    prior = []
    for i in range(16,24):
        f = raw/f'{i:02}.pt'
        assert digest(f)==hashes[f.name]
        item=load(f)
        assert ['hold',item['name']]==plan['names'][i] and item['fold']=='hold'
        assert len(item['rows'])==16
        prior.append((f.name,item))
    model = src.Model('L')
    db = src.train_images()
    _,opts,templates = src.load_manifest(a.config,Path.cwd(),'R4')['R4']
    assert opts.spatial and len(templates)==3
    proxy = src.load_proxy(job['predictor'],DEVICE)
    refiner = src.load_delta(job['refiner'],DEVICE)
    parent_dir = dest/'private-parents'
    folder = dest/'observations'
    if not a.check:
        assert (dest/'check.status').read_text().strip()=='0'
        assert (dest/'checked.sha').read_text().strip()==digest(Path(__file__))
        folder.mkdir(exist_ok=True)
        parent_dir.mkdir(exist_ok=True)
    calls = []
    def count(module, args):
        assert not a.check and args[0].shape[0]==1 and len(calls)<124
        calls.append(1)
    hook = model.net.g_s.register_forward_pre_hook(count)
    observations, unique, n = {},0,0
    with torch.no_grad():
        for f,item in prior:
            check = run_image(item,model,db,templates,proxy,refiner,parent_dir,calls,a.check)
            if not a.check:
                save(check,folder/f)
                observations[f]=digest(folder/f)
                unique+=check['distinct']
                n+=len(check['rows'])
    hook.remove()
    if a.check:
        assert len(calls)==0
        (dest/'checked.sha').write_text(digest(Path(__file__))+'\n')
        print('PASS archived features and rules, 128 states, no synthesis')
    else:
        assert unique==124 and n==128 and len(observations)==8
        assert len(list(parent_dir.glob('*.pt')))==124
        record = dict(gpu=plan['gpu'],torch=plan['torch'],states=n,candidates=n*K,
            distinct=unique,parent_syntheses=len(calls),prior_parents=unique-len(calls),
            candidate_syntheses=0,protocol=digest(protocol),source=digest(Path(__file__)),
            pilot_plan=digest(raw/'plan.json'),source_dependencies=checked,
            pilot_inputs={k:hashes[k] for k in observations},measurements=observations)
        (folder/'plan.json').write_text(json.dumps(record,indent=2)+'\n')
        print('PASS',n,'states',unique,'distinct parents',len(calls),'new syntheses',n*K,'cached candidates')


if __name__=='__main__':
    main()
