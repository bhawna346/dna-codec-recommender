#!/usr/bin/env python3
"""Offline accuracy/cost comparator for existing, fully blinded benchmark outcomes.
No model, simulator, sequence, recipe, or per-option recommendation is exported.
"""
import argparse,csv,json,math,statistics as st
from collections import defaultdict
FIELDS=('group','stratum_a','stratum_b','option','trial','success','metric')
def load(file):
    d=defaultdict(lambda:defaultdict(list)); strata={}; seen=set()
    with open(file,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if tuple(reader.fieldnames or ())!=FIELDS:raise ValueError('Unexpected columns; use template.')
        for n,r in enumerate(reader,2):
            if None in r or not all(v is not None and v.strip() for v in r.values()):
                raise ValueError(f'Incomplete row {n}')
            g,a,b,o,t,s,m=(r[k].strip() for k in FIELDS)
            if s not in ('0','1'):raise ValueError(f'Invalid success at row {n}')
            y=int(s); x=float(m)
            if not math.isfinite(x) or not 0<=x<=1 or (not y and x):
                raise ValueError(f'Use a predeclared normalized realised metric [0,1], zero on failure: row {n}')
            if strata.setdefault(g,(a,b))!=(a,b):raise ValueError('Stratum changed within group.')
            if (g,o,t) in seen:raise ValueError('Duplicate group/option/trial.')
            seen.add((g,o,t));d[g][o].append((y,x))
    if len(d)<5: raise ValueError('Need at least five independent groups for nested holdout.')
    common=set.intersection(*(set(o) for o in d.values()))
    if len(common)<2 or any(set(o)!=common for o in d.values()):
        raise ValueError('Original benchmark must already be balanced across groups; no outcome-dependent option filtering.')
    for g in sorted(d):
        replication_counts={len(outcomes) for outcomes in d[g].values()}
        if len(replication_counts)!=1:raise ValueError('Unequal replication across alternatives in one group.')
    return {g:{o:tuple(map(st.fmean,zip(*d[g][o]))) for o in sorted(common)} for g in d},strata
def strata_pool(train,s,held,kind):
    a,b=s[held]
    if kind=='joint': prefs=[lambda z:z==(a,b),lambda z:z[0]==a,lambda z:z[1]==b]
    elif kind=='first':prefs=[lambda z:z[0]==a]
    elif kind=='second':prefs=[lambda z:z[1]==b]
    elif kind=='pooled':prefs=[]
    else:raise ValueError('Unknown rule')
    for pred in prefs:
        pop=[g for g in train if pred(s[g])]
        if len(pop)>=2:return pop
    return train
def pick(d,s,train,held,kind,floor):
    if held in train:raise ValueError('Held-out group in training.')
    subset=strata_pool(train,s,held,kind)
    options=next(iter(d.values()))
    pop=[(st.fmean(d[g][o][0] for g in subset),st.fmean(d[g][o][1] for g in subset),o) for o in options]
    ok=[(v,r,o) for r,v,o in pop if r>=floor]
    # A predeclared abstention contributes zero in the scored outcomes.
    return max(ok)[2] if ok else None
def observed(d,g,o):
    return d[g][o] if o is not None else (0.,0.)
def run(d,s,floor):
    if not 0<=floor<=1:raise ValueError('Floor outside [0,1].')
    groups=sorted(d); kinds=('pooled','first','second','joint')
    adaptive=[]; pooled=[]; failed=0; assessed=[]
    for test in groups:
        train=[g for g in groups if g!=test]
        tuning=[]
        for rank,k in enumerate(kinds):
            vals=[observed(d,v,pick(d,s,[g for g in train if g!=v],v,k,floor)) for v in train]
            y,x=tuple(map(st.fmean,zip(*vals)))
            if y>=floor:tuning.append((x,y,-rank,k))
        failed+=not tuning
        policy=max(tuning)[3] if tuning else 'pooled'
        alt=pick(d,s,train,test,policy,floor)
        fix=pick(d,s,train,test,'pooled',floor)
        adaptive.append(observed(d,test,alt));pooled.append(observed(d,test,fix))
        assessed.append({'group':test,'pooled_success':pooled[-1][0],'blind_adaptive_success':adaptive[-1][0],
                         'pooled_metric':pooled[-1][1],'blind_adaptive_metric':adaptive[-1][1],
                         'pooled_abstained':fix is None,'blind_adaptive_abstained':alt is None})
    return {'n_groups':len(groups),'inner_folds_without_eligible_rule':failed,
            'prespecified_rate_floor':floor,
            'pooled_group_mean':dict(zip(('success','metric'),map(st.fmean,zip(*pooled)))),
            'blind_adaptive_group_mean':dict(zip(('success','metric'),map(st.fmean,zip(*adaptive)))),
            'paired_outcomes':assessed,'note':'Two blinded categorical strata; policy family chosen on grouped inner folds only. No option identities or tuned settings exported. No equivalence or deployment claim.'}
def self_test():
    d={str(i):{'X':(1,.5),'Y':(1,.3)} for i in range(6)}
    s={str(i):(str(i%2),str(i%3)) for i in range(6)}
    r=run(d,s,.9);assert r['blind_adaptive_group_mean']['metric']==.5
    d2={**d,'0':{'X':(0,0),'Y':(1,1)}}
    train=[g for g in d if g!='0']
    for k in ['joint','first','second','pooled']:
        assert pick(d,s,train,'0',k,.9)==pick(d2,s,train,'0',k,.9)
    assert all('option' not in x for x in r['paired_outcomes'])
    print('PASS synthetic grouping, held-out label invariance and output redaction')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('csv',nargs='?');p.add_argument('--floor',type=float);p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test()
    elif a.csv is None or a.floor is None:p.error('CSV plus a prespecified --floor is required.')
    else:
        d,s=load(a.csv);print(json.dumps(run(d,s,a.floor),indent=2,allow_nan=False))
