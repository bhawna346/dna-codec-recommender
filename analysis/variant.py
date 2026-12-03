import pandas as pd, numpy as np, xgboost as xgb, sys
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
d=pd.read_csv('results_full.csv'); d['code_rate']=d.groupby('codec_config').code_rate.transform(lambda s:s.fillna(s.median())); d['dens']=d.code_rate/d.initial_coverage
d['ch']=d.fidelity+'|sd'+d.sequencing_depth.astype(str)+'|age'+d.aging_halflives.astype(str)
X=pd.DataFrame({'low_fidelity':(d.fidelity=='low').astype(int),'sequencing_depth':d.sequencing_depth,'aging_halflives':d.aging_halflives,'physical_redundancy':d.initial_coverage,'code_rate':d.code_rate})
for f in sorted(d.codec.unique()): X['fam_'+f]=(d.codec==f).astype(int)
y=d.success.values
mono='(-1,1,-1,1,-1,0,0,0,0)'
res={}
for name,extra in [('plain',{}),('monotone',{'monotone_constraints':mono})]:
    P=dict(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.9,colsample_bytree=0.9,eval_metric='logloss',**extra)
    oof=np.zeros(len(d))
    for tr,te in GroupKFold(6).split(X,y,d.ch): oof[te]=xgb.XGBClassifier(**P).fit(X.iloc[tr],y[tr]).predict_proba(X.iloc[te])[:,1]
    d['p']=oof; h=(d.fidelity=='high').values
    out=[]
    for c,g in d.groupby('ch'):
        orc=g[g.success==1].dens.max() if g.success.any() else 0
        row={'ch':c,'orc':orc}
        for t in [0.8,0.9,0.95]:
            cand=g[g.p>=t].sort_values(['dens','p'],ascending=False)
            if len(cand): pk=cand.iloc[0]; row[f's{t}']=pk.success; row[f'd{t}']=pk.dens*pk.success; row[f'k{t}']=f'{pk.codec_config}@{pk.initial_coverage}'
            else: row[f's{t}']=0; row[f'd{t}']=0; row[f'k{t}']='ABSTAIN'
        out.append(row)
    O=pd.DataFrame(out); Hh=O[O.ch.str.startswith('high')]; L=O[O.ch.str.startswith('low')]
    print(name,'AUC',round(roc_auc_score(y,oof),3),'AUC_high',round(roc_auc_score(y[h],oof[h]),3),'Brier_high',round(brier_score_loss(y[h],oof[h]),3))
    for t in [0.8,0.9,0.95]:
        print(f'  tau {t}: high decoded {int(Hh[f"s{t}"].sum())}/12, %oracle {Hh[f"d{t}"].sum()/Hh.orc.sum():.3f}; low: abstain {int((L[f"k{t}"]=="ABSTAIN").sum())}/12, decoded {int(L[f"s{t}"].sum())}')
    O.to_csv(f'variant_{name}.csv',index=False)
    res[name]=O
# bootstrap monotone vs fidelity-aware static (0.19961 each high channel)
rng=np.random.default_rng(0); Hh=res['monotone'][res['monotone'].ch.str.startswith('high')].reset_index(drop=True)
for t in [0.8,0.9,0.95]:
    r=[Hh.iloc[rng.integers(0,12,12)][f'd{t}'].mean()/0.19961 for _ in range(10000)]
    print('mono',t,'vs fid-aware static', round(Hh[f'd{t}'].mean()/0.19961,2), np.round(np.percentile(r,[2.5,97.5]),2))
print(res['monotone'][['ch','k0.8','s0.8','k0.9','s0.9','k0.95','s0.95']].to_string())
