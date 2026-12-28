"""Training-curve table. Keep the sample fraction distinct from the fit mix."""
import argparse
import csv
import json
import math
import random
from pathlib import Path
from audit import load
from measure_fraction import write_csv
from states import batches


def overlap(folder,history):
    """Compare all shared decision depths, also counting partial matches."""
    refs=load(folder/'encoded/labels.json')
    pool={}
    for r in history:
        tag=r['tag']
        plan=load(folder/tag/'visits/plan.json')
        for image,path in plan['paths'].items():
            teacher=refs[image]['moves']
            for t in range(1,min(31,len(path),len(teacher))+1):
                matched=len(set(map(tuple,path[:t])) & set(map(tuple,teacher[:t])))
                sampled=t in plan['times'][image]
                for key in ('all',tag):
                    counts=pool.setdefault((key,t),[0,0,0,0,0,0])
                    for j,x in enumerate((1,matched==t,matched,int(sampled),
                                          sampled and matched==t,matched*int(sampled))):
                        counts[j]+=x
    rows=[]
    for (key,t),(n,equal,matched,k,same,hits) in sorted(pool.items()):
        rows.append(dict(round=key,edits=t,shared=n,identical=equal,
                         different=n-equal,common_actions=matched,
                         action_overlap=matched/(t*n),sampled=k,
                         sample_identical=same,sample_common_actions=hits,
                         sample_overlap=hits/(t*k) if k else None))
    write_csv(folder/'state_overlap.csv',rows)


def table(folder):
    with (folder/'fixed_probe.csv').open() as f:
        probe = {(r['model'],r['region']):r for r in csv.DictReader(f)}
    history = load(folder/'rounds.json')
    overlap(folder,history)
    verification = load(folder/'checked.json')
    assert len(history)==len(verification)
    result=[]
    visits = 0
    exposures = epochs_so_far = 0
    labels=load(folder/'encoded/labels.json')
    sizes={n:len(v['moves'])+int(v['stop']) for n,v in labels.items()
           if v['group']=='fit' and v['moves']}
    executed=selected_updates=0
    for record,checked in zip(history,verification):
        tag = record['tag']
        i = record['round']
        assert i==checked['round'] and checked['selected']==record['selected']
        visits+=record['visited']
        epochs=record['action_epochs']
        exposures+=record['per_epoch']*epochs
        epochs_so_far+=epochs
        plan=load(folder/tag/'visits/plan.json')
        action=load(folder/tag/'action/config.json')
        halt=load(folder/tag/'stop/config.json')
        assert action['args']['aggregate'] and not action['args']['limit']
        assert list(plan['times'])==action['train_names']
        slots=[]
        offset=0
        for name in action['train_names']:
            sizes[name]+=len(plan['times'][name])
            slots.append(list(range(offset,offset+sizes[name])))
            offset+=sizes[name]
        opts=action['args']
        logs=[json.loads(line) for line in
              (folder/tag/'action/progress.jsonl').read_text().splitlines()]
        assert len(logs)==epochs+1
        batch,share=opts['batch'],opts['share']
        assert offset==record['per_epoch']
        updates=math.ceil(sum(math.ceil(n/share) for n in sizes.values())/batch)
        check=list(batches(slots,None,batch,share,random.Random(opts['seed'])))
        assert len(check)==updates
        assert sorted(i for _,_,ids in check for i in ids)==list(range(offset))
        halt_updates=math.ceil(len(halt['train_names'])/64)
        assert opts['epochs']==epochs and halt['args']['epochs']==60
        n_updates=updates*epochs+halt_updates*60
        executed+=n_updates
        selected_updates+=updates*record['action_epoch']
        pick=record['selected']
        n=record['visited']
        row = dict(round=i,model=tag,training_images=record['images'],
            visited=n,selected=pick,query_pct=100*pick/n,selected_images=record['sampled_images'],
            cumulative_visited=visits,aggregate=record['cumulative'],unique=checked['unique'],
            repeats_this_round=checked['repeated'],novel=checked['novel'],
            novel_after_start=checked['novel_noninitial'],initial=record['origins'],
            student_stop=record['sampled_stop'],teacher_stop=record['stops'],
            shared_stop=checked['stopped_and_teacher_stop'],after_step15=checked['late'],
            outside_teacher_path=record['off_path'],teacher_matches=record['matches'],
            beyond_teacher=checked['beyond_teacher'],different_shared=checked['different_shared'],
            same_noninitial=checked['same_noninitial'],order_only=checked['order_only'],
            matched_step_off_path_pct=100*checked['different_shared']/
                (checked['different_shared']+checked['same_noninitial']),
            visited_shared=checked['all_visited_shared'],visited_different=checked['all_visited_different'],
            visited_beyond=checked['all_visited_past_end'],
            matches_after_first=record['matches_after_first'],student_in_support=checked['teacher_support'],
            student_moves_queried=checked['selected_to_move'],mean_actions=record['moves']/record['images'],
            demonstrations=10844,states_per_epoch=record['per_epoch'],
            student_pct_per_epoch=100*record['cumulative']/record['per_epoch'],
            action_epochs=epochs,used_action_epoch=record['action_epoch'],
            halt_epochs=60,used_halt_epoch=record['stop_epoch'],
            action_steps_per_epoch=updates,action_steps=updates*epochs,
            halt_steps_per_epoch=halt_updates,halt_steps=halt_updates*60,
            updates=n_updates,cumulative_updates=executed,
            inherited_action_steps=selected_updates,
            selected_stop_steps=halt_updates*record['stop_epoch'],
            action_nll_0=logs[0]['expert']['nll'],
            action_nll_12=logs[12]['expert']['nll'],
            action_nll_last=logs[-1]['expert']['nll'],
            training_nll_12=logs[12]['train_nll'],
            training_nll_last=logs[-1]['train_nll'],
            student_state_exposures_to_date=exposures-10844*epochs_so_far,
            total_action_training_exposures_to_date=exposures,
            action_validation_nll=record['nll'],halt_validation_bce=record['stop_bce'],
            fixed_nll=probe[tag,'all']['nll'],early_nll=probe[tag,'steps1-15']['nll'],
            late_nll=probe[tag,'steps16-31']['nll'],
            val8_gain_db=record['val8'],val32_gain_db=record['val32'],
            val32_byte_delta=record['val_bytes'],val32_mean_actions=record['val_attempted'],
            stop_target=checked['val_stop']['target'],stop_mae=checked['val_stop']['mean_absolute_error'],
            peak_training_mib=record['peak_mib'],sha256=record['checkpoint'])
        result.append(row)
    write_csv(folder/'training.csv',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    for r in table(args.folder):
        print(r['model'],r['visited'],r['selected'],r['unique'],r['states_per_epoch'],
              'validation 8 and 32',round(r['val8_gain_db'],4),round(r['val32_gain_db'],4))
