"""Audit repeated steps, returns to a former latent and associated GT errors."""
from report import ROOT,load,save_csv,vector,ratio
from collections import Counter
import numpy as np
def record(arm,i,s,t):
    delta={};visited={()}
    last=None;new_undo=0;back=0;streak=0;longest=0;max_shift=0
    for a in t['actions']:
        if a is None:
            streak=0;last=None
            continue
        ix,m=a
        if delta.get(ix,0)*m<0:new_undo+=1
        delta[ix]=delta.get(ix,0)+m
        if delta[ix]==0:del delta[ix]
        key=tuple(sorted(delta.items()))
        if key in visited:back+=1
        visited.add(key)
        if delta:max_shift=max(max_shift,max(map(abs,delta.values())))
        streak=streak+1 if last==a else 1
        longest=max(streak,longest);last=a
    assert back<=t['repeat_moves'] and new_undo<=t['repeat_moves']
    return dict(arm=arm,name=t['name'],i=i,passes=t['passes'],decisions=t['planned'],no_op=t['no_ops'],
                repeat=t['repeat_moves'],undo=new_undo,back=back,distinct_states=len(visited),
                longest_streak=longest,max_shift=max_shift,chosen=t['chosen_depth'],selected_on_path=t['on_path'],
                edited=t['edits'],L_sse=s['sse'],sse=t['sse'],worse=t['sse']>s['sse'],sse_diff=t['sse']-s['sse'])
def run():
    all_rows=[];summary=[]
    for k in range(5,17):
        arm=f'Z{k:02}'
        if not (ROOT/'runs'/arm/'z_audit.json').exists():continue
        l,r=load(arm,'hold')
        items=[record(arm,i,a,b) for i,(a,b) in enumerate(zip(l,r))]
        all_rows.extend(items)
        worst=max(items,key=lambda row: row['sse_diff'])
        def cnt(f):return sum(f(row) for row in items)
        d=dict(arm=arm,no_op=cnt(lambda row:row['no_op']),total_moves=cnt(lambda row:row['decisions']),
               repeat=cnt(lambda row:row['repeat']),undo_moves=cnt(lambda row:row['undo']),
               revisits=cnt(lambda row:row['back']),images_with_cycle=cnt(lambda row:row['back']>0),
               images_streak3=cnt(lambda row:row['longest_streak']>=3),max_abs_shift=max(t['max_shift'] for t in items),
               packet_on_path=cnt(lambda row:row['selected_on_path']),
               worst_name=worst['name'],worst_sse_delta=worst['sse_diff'],gain_without_worst=ratio(
               sum(vector(l))-worst['L_sse'],sum(vector(r))-worst['sse']))
        summary.append(d)
        print(arm,'no-op {no_op}, moves {total_moves}, repeat {repeat}, undo {undo_moves}, {images_with_cycle} cyclic images, {images_streak3} streak3, worst {worst_name} {worst_sse_delta:.0f}'.format(**d))
    save_csv(ROOT/'z_cycles.csv',summary)
    save_csv(ROOT/'z_cycles_by_image.csv',all_rows)
if __name__=='__main__':run()

