"""Offline audit. Inputs: the five archived CSV/JSON tables named below."""
from pathlib import Path
import sys,csv,statistics as st,collections,json
import numpy as np
from scipy.stats import rankdata
from itertools import product
from frozen_stratified_baseline import run
p=Path(sys.argv[1])
def rows(n):
 with (p/n).open() as f: return list(csv.DictReader(f))
R=rows('robustness_per_channel.csv')
J=(p/'robustness_summary.json').read_text(); J=json.loads(J)
T=rows('results_transfer.csv'); jobs={r['job_id']:r for r in T}
assert len(jobs)==len(T)
rng=np.random.default_rng(0); tests={}
fixed=np.array([float(r['fixed_dens']) for r in R])
for k in ('lookup','xgb_nested','xgb_0.8','xgb_0.9','xgb_0.95','lr_nested','lr_0.8','lr_0.9','lr_0.95'):
 a=np.array([float(r[k+'_dens']) for r in R]); dif=a-fixed
 ids=rng.integers(0,len(R),size=(10000,len(R)))
 bt=np.percentile(a[ids].mean(1)/fixed[ids].mean(1),[2.5,97.5])
 signs=rng.choice([-1,1],size=(20000,len(R)))
 perm=float(((signs*dif).mean(1)>=dif.mean()).mean())
 ranks=rankdata(abs(dif))[dif!=0]
 obs=rankdata(abs(dif))[dif>0].sum()
 exact=sum(sum(v for s,v in zip(mask,ranks) if s)>=obs-1e-12 for mask in product([0,1],repeat=len(ranks)))/2**len(ranks)
 tests[k]={'archive_order_bootstrap':bt.tolist(),'mc_one_sided':perm,'rank_exact_one_sided':exact,'archived_wilcoxon':J['lookup_aging_aware' if k=='lookup' else k]['wilcoxon_p']}
holm={}; mx=0
for i,(k,v) in enumerate(sorted(((k,J[k]['perm_p']) for k in ('xgb_0.8','xgb_0.9','xgb_0.95')),key=lambda z:z[1])):
 mx=max(mx,min(1,(3-i)*v));holm[k]=mx
transfer=collections.defaultdict(list);expected=set();shared=0
for r in R:
 shared+=r['fixed_pick']==r['xgb_nested_pick']
 for arm,key in [('fixed','fixed_pick'),('adaptive','xgb_nested_pick')]:
  for n in range(3):
   job=f"{r['channel']}|{r[key]}|{n}";expected.add(job);t=jobs[job]; y=int(t['success'])
   transfer[arm].append((y,y*float(t['code_rate'])/int(t['design'].split('@')[-1]) if y else 0))
assert expected==set(jobs)
summary={k:{'slots':len(v),'successes':sum(x[0] for x in v),'mean_density':st.mean(x[1] for x in v)} for k,v in transfer.items()}
res={'transfer':summary,'unique_runs':len(jobs),'shared_channels':shared,'transfer_ratio':summary['adaptive']['mean_density']/summary['fixed']['mean_density'],'tests':tests,'three_threshold_holm_using_archived_p':holm}
channels=sorted(r['channel'] for r in R); orig={r['channel']:r for r in R}; allout={}
keep={'RS_low','RS_medium','Fountain_low','Fountain_medium','Aeon_low','Aeon_medium'}
for r in rows('results_full.csv')+rows('results_edge.csv'):
 g=f"{r['fidelity']}|sd{r['sequencing_depth']}|age{r['aging_halflives']}"; a=r['codec_config']
 if g in orig and a in keep and r['rep']=='0':
  assert float(r['code_rate'])>0
  allout.setdefault((g,a+'@'+r['initial_coverage']),r)
common=sorted(set.intersection(*(set(o for c,o in allout if c==g) for g in channels)))
assert all(orig[g][k] in common for g in channels for k in ('xgb_nested_pick','fixed_pick'))
# Opaque IDs; groups and levels represent existing recorded strata.
D={};S={};existing=collections.defaultdict(list)
scale=max(float(r['code_rate'])/int(r['initial_coverage']) for (g,o),r in allout.items() if o in common)
for i,g in enumerate(channels):
 label=f'G{i:02}'; _,depth,age=g.split('|'); S[label]=(age,depth);D[label]={}
 for j,o in enumerate(common):
  r=allout[g,o]; y=int(r['success']);m=y*float(r['code_rate'])/int(r['initial_coverage'])/scale
  D[label][f'O{j:02}']=(y,m)
  for names,key in [('archived_ml','xgb_nested_pick'),('archived_fixed','fixed_pick')]:
   if orig[g][key]==o: existing[names].append((y,m))
b=run(D,S,.95)
bs={k:{'mean_recovery':st.mean(y for y,m in v),'mean_density':st.mean(m for y,m in v)*scale} for k,v in existing.items()}
for a,k in [('pooled','pooled_group_mean'),('new_non_ml','blind_adaptive_group_mean')]:
 bs[a]={'mean_recovery':b[k]['success'],'mean_density':b[k]['metric']*scale}
res['restricted_common_support_sensitivity']={'channels':len(channels),'candidate_options':len(common),'one_existing_trial_per_cell':True,'training_recovery_floor':.95,'training_folds_without_eligible_rule':b['inner_folds_without_eligible_rule'],'observed':bs,'caution':'Retrospective rep-0 slice; frozen ML choices were not refit for the restricted grid. Not independent of the original analysis, nor a replicated or equivalence result.'}
print(json.dumps(res,indent=2))
