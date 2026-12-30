"""Frozen starting point, disjoint training/development data and encoder-only inputs."""
from copy import deepcopy
import json
from pathlib import Path

import torch

from action_bank import regions
from base import Model, DEVICE, sha, HERE
from block_feedback import Truth, energy, measure
from block_rollout import Sampler, root
from dynamic_codec import load_manifest, make_scene
from pack import Coder
from policy_data import partitions, train_images, train_labels, label
from reduced_delta import load_delta
from reduced_proxy import load_proxy
from search import luma


def split():
    p=partitions()
    folds=dict(fit=p['train'][:583],hold=p['train'][583:],val=p['val'],test=p['test'])
    assert list(map(len,folds.values()))==[583,64,16,664]
    assert len(set(sum(folds.values(),[])))==1327
    return folds


def init_jobs():
    suite=HERE/'ops/roi664_reduced.json'
    assert sha(suite.read_bytes())=='30a96c3173a26754ab71fdf6e06c89a0aff6f06cc24703d39c50216376c53d8e'
    ref={row['name']:row for row in json.loads(suite.read_text())}
    return {False:dict(ref['R4_roi_zero_scaled'],stable_ties=True),
            True:ref['R4_roi_one_joint']}


class Bank:
    def __init__(self,config,*,one=False,period=8,graph=True):
        self.folds=split()
        self.one=one
        self.config=config
        self.job=init_jobs()[one]
        self.model=Model('L')
        self.net=self.model.net
        self.coder=Coder(self.model)
        self.reference,self.options,self.templates=load_manifest(config,Path.cwd(),'R4')['R4']
        self.actor=deepcopy(self.reference).requires_grad_(True).eval()
        assert sum(p.numel() for p in self.actor.parameters())==10983
        d=self.job
        if not one:
            assert sha(Path(d['predictor']).read_bytes())==d['sha256']
            self.predictor=load_proxy(d['predictor'],DEVICE)
        else:
            self.predictor=None
        assert sha(Path(d['refiner']).read_bytes())==d['refiner_sha256']
        self.delta=load_delta(d['refiner'],DEVICE).__self__
        self.sampler=Sampler(self.net,self.templates,self.delta,period=period,stable=not one,graph=graph)
        self.db=train_images()
        self.labels=train_labels('overnight-1227/masks')
        self.eligible=set(self.folds['fit']+self.folds['hold']+self.folds['val'])
        self.cache={}
        self.baselines={}

    @torch.no_grad()
    def get(self,name):
        if name not in self.eligible:
            raise ValueError('Training bank is forbidden from loading test images')
        if name not in self.cache:
            scene=make_scene(self.model,self.coder,*self.db.read([name]),reuse=True)
            state=scene.state
            if not state.core.any():
                self.cache[name]=(None,None)
                return self.cache[name]
            obs=None if self.one else self.predictor(scene,self.templates[0])
            # Teacher values are kept separate from the zero-synthesis observation.
            error=measure(self.net,state.q,scene.corr,luma(state.image))
            start=root(self.net,scene,error if self.one else obs)
            gt=label(self.labels,name)
            truth=Truth(gt,error,energy(error,start.masks,gt))
            self.cache[name]=(start,truth)
        return self.cache[name]

    def trainable(self):
        return list(self.actor.parameters())
