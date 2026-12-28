"""FTIC-L frame editing with one score function per proposal round (default one)."""
from dataclasses import dataclass,replace
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from action_bank import apply_moves, propose, regions
from base import DEVICE, now, sha
from dynamic_cache import FrameCache, finish
from dynamic_extend import extend, schedule
from dynamic_feedback import feedback_plan, measure, project
from dynamic_rounds import rounds
from dynamic_policy import load_actor, trajectory
from edit_world import observe, weighted
from impulse import pack_support, pad_support
from response_codec import load_actor as load_teacher
from response_policy import indicators, plan
from search import luma
from search_student import State
from dynamic_geometry import bit_count, block_header, propose_blocks
from dynamic_sensitivity import sensitivity
from dynamic_spatial import load_spatial, predict
from template_world import bank, convolutional_gradient, load_templates


@dataclass(frozen=True)
class Options:
    steps: int = 16
    direct: int = 128
    saving: int = 16
    mode: str = 'dynamic'
    reserve: float = 3.
    selection: str = 'last'
    risk_limit: float = .15
    feedback: int = 0
    max_feedback: int = 1
    rounds: int = 1
    proposal: str = "raw"
    derivative: str = "none"
    extension: str = "none"
    ridge: float = .25
    reveal: int = 4
    extra: int = 128
    spatial: bool = False
    dictionary: str = 'shared'
    fraction: float = 1.
    def __post_init__(self):
        if type(self.steps) is not int or not 0<=self.steps<=32:
            raise ValueError('Expected an integer budget in 0..32')
        if not 1<=self.direct<=256 or not 0<=self.saving<=32:
            raise ValueError('Invalid candidate budget')
        if self.dictionary not in ('shared','rank','feature','response','both') or not 0<self.fraction<=1:
            raise ValueError("Bad kernel combination")
        if self.dictionary!='shared' and (self.derivative!='none' or self.extension!='none'):
            raise ValueError("Kernel decomposition requires convolutional proposals")
        if type(self.spatial) is not bool or (self.spatial and
                (self.feedback or self.derivative!='none')):
            raise ValueError("Spatial calibration uses the original reconstruction")
        if self.extension not in ('none','tail','project','detail') or not (
                type(self.extra) is int and 1<=self.extra<=256 and type(self.reveal) is int and
                0<=self.reveal<=32 and 0<self.ridge<=10):
            raise ValueError("Invalid extension parameters")
        if self.extension!='none' and (self.feedback or self.derivative!='none' or
                (self.reveal and (self.rounds!=1 or self.mode!='dynamic'))):
            raise ValueError("Delayed availability requires one dynamic proposal round")
        if self.derivative not in ('none','image','both'):
            raise ValueError("Unrecognized sensitivity option")
        if self.proposal not in ('raw','norm','net','mixed','ratio','uncertain'):
            raise ValueError("Unsupported proposal ranking")
        if type(self.rounds) is not int or not 1<=self.rounds<=8:
            raise ValueError("Invalid number of proposal rounds")
        if self.rounds>1 and (self.feedback or self.mode=='tangent' or self.selection!='last'):
            raise ValueError("Re-proposal uses the last safe prefix and measured checkpoints")
        if (type(self.feedback) is not int or not 0<=self.feedback<=32 or
                type(self.max_feedback) is not int or not 1<=self.max_feedback<=31):
            raise ValueError("Invalid feedback schedule")
        if self.feedback and (self.mode!='dynamic' or self.selection in ('risk','expected')):
            raise ValueError("Feedback uses fixed dynamic coefficients and measured entropy")
        if self.mode not in ('dynamic','teacher','rule','tangent'):
            raise ValueError('Unknown actor')
        if self.selection not in ('last','peak','risk','expected') or self.reserve<0:
            raise ValueError('Invalid prefix rule')
        if not 0<=self.risk_limit<=1:
            raise ValueError('Invalid risk limit')


class Scene(NamedTuple):
    packet: bytes
    state: State
    r: torch.Tensor
    h: torch.Tensor
    corr: torch.Tensor
    dy: float
    baseline_time: float
    cache: FrameCache | None = None


def load_manifest(path,root=None,method=None,steps=None,validation=False):
    entries = json.loads(Path(path).read_text())
    root = Path(root or Path(path).parent)
    loaded = {}
    for row in entries:
        name = row['name']
        if method is not None and name!=method:
            continue
        if name=='L' or name in loaded or not name.replace('_','').isalnum():
            raise ValueError('Expected unique method labels')
        files = {}
        for key in ('weights','templates','world_weights'):
            if row.get(key):
                file = root/row[key]
                if not (validation and not row.get(key+'_sha256')):
                    if sha(file.read_bytes())!=row[key+'_sha256']:
                        raise ValueError('File mismatch '+str(file))
                files[key] = file
        options = Options(**row['config'])
        if steps is not None:
            options = replace(options,steps=steps)
        if options.mode=='dynamic':
            actor = load_actor(files['weights'],DEVICE)
            if options.selection in ('risk','expected') and actor.rate_head is None:
                raise ValueError('No fitted risk head')
        else:
            actor = load_teacher(files.get('weights'),DEVICE)
        loader = load_spatial if options.spatial else load_templates
        tmpl = loader(files['templates'],files['world_weights'],DEVICE)
        if options.dictionary!='shared':
            other = torch.load(files['templates'],map_location=DEVICE,weights_only=True)['priority']
            raw = tmpl[0]
            mixed = other if options.fraction==1 else torch.lerp(raw,other,options.fraction)
            score = raw if options.dictionary=='response' else mixed
            effect = mixed if options.dictionary in ('response','both') else raw
            tmpl = effect,tmpl[1],tmpl[2],score
        loaded[name] = actor,options,tmpl
    if method is not None and method not in loaded:
        raise ValueError('Unknown policy '+method)
    if not loaded:
        raise ValueError('Empty configuration')
    return loaded


@torch.no_grad()
def make_scene(model,coder,x,core,box,dy=1.,*,reuse=False):
    dy = float(np.float32(dy))
    if not .25<=dy<=3.:
        raise ValueError('Unsupported quantizer')
    start = now()
    y,z = model.enc(x,box)
    y = y/dy
    q,r = y.round(),z.round()
    if reuse:
        cache = FrameCache(coder,r,dy)
        mu,sd,corr = cache.context(q)
        original = cache.encode(q)
        s = State(y,q,mu/dy,sd/dy,x,core,box)
        return Scene(original,s,r,cache.h,corr,dy,now()-start,cache)
    original = coder.encode(q,r,dy)
    elapsed = now()-start
    zh = r+model.med
    net = model.net
    h = torch.cat((net.h_mean_s(zh),net.h_scale_s(zh)),1)
    mu,sd,corr = net.tca(h,q*dy)
    return Scene(original,State(y,q,mu/dy,sd/dy,x,core,box),r,h,corr,dy,elapsed)


@torch.no_grad()
def make_table(net,scene,opts,templates,used=None):
    """One table, no candidate probing. The default uses only convolution."""
    s,dy = scene.state,scene.dy
    masks = regions(s)
    ranking = templates[3] if len(templates)==4 else None
    templates = templates[:3]
    if dy!=1:
        templates = (templates[0]*dy,templates[1]*dy,templates[2])
    if opts.derivative=='none':
        rec = net.g_s(s.q*dy+.5*scene.corr.tanh()).clamp(0,1)
        err = luma(rec)-luma(s.image)
        grad = convolutional_gradient(err,masks,templates[0] if ranking is None else ranking*dy)
        context = None
    else:
        err,grad,context = sensitivity(net,scene,masks,opts.derivative=='both')
    pool = max(64,opts.direct)
    side = s.q.size(-1)
    proposer = propose if side==16 else propose_blocks
    if opts.proposal=='raw':
        all_actions = proposer(net,s,grad,pool,max(16,opts.saving),used)
    else:
        weights = (masks[:,:3]*err.new_tensor([.8,.18,.02])[None,:,None,None]).sum(1)
        kernels = templates[0].square()
        if opts.proposal=='uncertain':
            kernels = kernels+templates[1].square()
        energy = F.conv2d(weights[:,None],kernels[:,None],padding=24,stride=16)
        all_actions = propose_blocks(net,s,grad,pool,max(16,opts.saving),used,energy,opts.proposal)
    ix = torch.cat([torch.arange(opts.direct),torch.arange(pool,pool+opts.saving)]).to(s.q.device)
    act = {k:v[ix] for k,v in all_actions.items()}
    if opts.dictionary=='rank':
        original = convolutional_gradient(err,masks,templates[0])
        act['feature'][:,0] = -original.flatten()[act['ids']]*act['delta']
    if opts.extension!='none':
        act = extend(net,s,grad,masks,err,act,templates[0],opts,used)
    header = block_header(s.q,act['ids'],act['delta'])
    correction = (torch.zeros_like(header) if context is None else
                  context.flatten()[act['ids']]*act['delta'])
    support = pad_support([pack_support(err,masks)])
    actions = {k:v[None] for k,v in act.items()}
    if opts.spatial:
        table = predict(support,actions,header[None],templates,side,luma(rec))
    elif opts.feedback or side!=16:
        table,dictionary = project(support,actions,header[None],templates,side,correction[None])
    else:
        table = bank(support,actions,correction[None],header[None],templates,context=context is not None)
    table.update(actions,initial=(masks*err[:,None].square()).sum((2,3)),
                 area=masks.sum((2,3)),base_rate=bit_count(net,s)[:,None])
    obs = observe(table,torch.arange(len(act['ids']),device=ix.device))
    return (obs,dictionary) if opts.feedback else obs


def rate_risk(params,paths,spent):
    """Add predicted bit discrepancies and uncertainty for each visited prefix."""
    mean = spent+paths.float() @ params[:,0]
    scale = (1.+paths.float() @ F.softplus(params[:,1])).sqrt()
    return torch.sigmoid(mean/scale)


def select(history,paths,form,base,opts):
    error = torch.stack([r.error[0,0] for r in history])
    bits = torch.stack([r.spent[0,0] for r in history])
    value = weighted(base)-weighted(error)
    valid = (value>0)&(error[:,3]<=1.01*base[3])
    idx = torch.arange(1,len(history)+1,device=bits.device)
    safe = valid & (bits<=-opts.reserve)
    risk = None
    if opts.selection in ('risk','expected'):
        if form is None or form.rate is None:
            raise ValueError('Expected rate distribution coefficients')
        risk = rate_risk(form.rate[0],paths,bits)
        if opts.selection=='expected':
            value = value*(1-risk)
            safe = valid
        else:
            safe = valid & (risk<=opts.risk_limit)
            # With no low-risk alternative retain the lowest-risk improving prefix.
            value = torch.where(safe.any(),value,-risk)
    allowed = torch.where(safe.any(),safe,valid)
    if opts.selection=='last':
        selected = int(torch.where(allowed,idx,0).max())
    else:
        top = value.masked_fill(~allowed,-torch.inf).argmax()
        selected = int(torch.where(allowed.any(),1+top,0))
    pred_risk = float(risk[selected-1]) if selected and risk is not None else None
    return selected,pred_risk


def make_plan(obs,actor,opts):
    if opts.mode=='dynamic':
        if opts.extension!='none' and opts.reveal:
            history,form = schedule(obs,actor,opts)
            return history,form,1
        if hasattr(actor,'block'):
            return actor.block(obs,opts.steps,torch.zeros_like(obs.base_rate)),None,1
        history,form = trajectory(obs,actor,opts.steps)
        return history,form,1
    if opts.mode=='tangent':
        # Historical control is only imported during ablations.
        from validation_tangent import scheduled
        if opts.steps!=16:
            raise ValueError('Original one-pass tangent uses a 16-step horizon')
        counter = {}
        history = scheduled(obs,(actor,'tangent16',counter),16)
        return history,None,counter['actor_calls']
    history = plan(obs,actor,opts.steps)
    return history,None,len(history) if actor is not None else 0


@torch.no_grad()
def correct(net,coder,scene,actor,opts,templates,*,obs=None,log=None):
    """Select at most one additional candidate packet. No iterative file search."""
    s = scene.state
    stats = dict(passes=0,probes=0,planned=0,attempted=0,reason='stop',rate_estimate=0.,
                 trial_bytes=0,stopped=False,guard_delta=0.,path_edits=0,selected_earlier=False,
                 reconstructions=0,image_backward=0,rate_backward=0,preliminary_scores=0,
                 actor_calls=0,calibrator_calls=0,decisions=0,estimated_risk=None,
                 predicted_bits=0.,risk_calls=0,feedback_calls=0)
    unchanged = (scene.packet,s.q,stats)
    if not opts.steps or not s.core.any():
        return unchanged
    if obs is None:
        obs = make_table(net,scene,opts,templates)
    if opts.rounds>1:
        return rounds(net,coder,scene,actor,opts,templates,obs,stats,log,make_table)
    cache = {}
    if opts.feedback:
        obs,dictionary = obs
        trace,form,cache = feedback_plan(net,scene,obs,dictionary,actor,opts)
        calls = 1
    else:
        trace,form,calls = make_plan(obs,actor,opts)
    base = obs.distortion.initial[0]
    paths = indicators(trace,obs.valid.shape[1])[:,0,0]
    length = int(paths[-1].sum())
    stats.update(passes=1,reconstructions=1+len(cache),feedback_calls=len(cache),
                 actor_calls=calls,calibrator_calls=1,
                 image_backward=int(opts.derivative!='none'),rate_backward=int(opts.derivative=='both'),
                 risk_calls=int(form is not None and form.rate is not None),
                 planned=length,decisions=len(trace),stopped=length<opts.steps)
    n,risk = select(trace,paths,form,base,opts)
    if log is not None:
        for t,item in enumerate(trace):
            k = int(item.choice[0,0])-1
            if k<0:
                break
            log.append(dict(step=t+1,position=int(obs.ids[0,k]),column=k,delta=int(obs.delta[0,k]),
                            predicted_bits=float(item.spent[0,0]),saving=bool(obs.features[0,k,10]),
                            predicted_sse=float(weighted(item.error[0,0])),selected=t<n))
    if not n or not length:
        return unchanged
    chosen = paths[n-1]
    q = apply_moves(s.q,dict(ids=obs.ids,delta=obs.delta),chosen[None])
    diff = (q-s.q).abs()
    count = int(diff.sum())
    assert count==int(chosen.sum()) and 0<count<=length<=opts.steps and diff.max()<=1
    if count in cache:
        current,bits = cache[count]
    else:
        current,bits,_ = measure(net,scene,obs,q)
    stats.update(attempted=count,path_edits=length,selected_earlier=count<length,
                 predicted_bits=float(trace[n-1].spent[0,0]),rate_estimate=float(bits),
                 guard_delta=float(weighted(current)-weighted(base)),estimated_risk=risk,
                 reconstructions=1+len(cache)+int(count not in cache))
    if current[3]>base[3]*1.01 or weighted(current)>=weighted(base):
        stats['reason'] = 'quality'
        return unchanged
    trial = finish(scene,coder,q)
    stats['trial_bytes'] = len(trial)
    if len(trial)>len(scene.packet):
        stats['reason'] = 'bytes'
        return unchanged
    stats['reason'] = 'accepted'
    return trial,q,stats


@torch.no_grad()
def variants(model,coder,x,c,box,methods,dy=1.,share=False):
    t = now()
    scene = make_scene(model,coder,x,c,box,dy)
    shared_time = now()-t
    output = {'L':(scene.packet,scene.state.q,dict(seconds=scene.baseline_time,reason='original'))}
    cache = {}
    for key,(actor,config,templates) in methods.items():
        start = now()
        obs = None
        if share and config.steps and c.any():
            k = (config.direct,config.saving,id(templates),bool(config.feedback),config.proposal,config.derivative,
                 config.extension,config.extra,config.ridge,config.spatial)
            if k not in cache:
                cache[k] = make_table(model.net,scene,config,templates)
            obs = cache[k]
        packet,edited,stats = correct(model.net,coder,scene,actor,config,templates,obs=obs)
        stats['seconds'] = None if share else shared_time+now()-start
        assert len(packet)<=len(scene.packet)
        assert config.mode!='dynamic' or stats['actor_calls']<=config.rounds
        output[key] = (packet,edited,stats)
    return output,scene.r
