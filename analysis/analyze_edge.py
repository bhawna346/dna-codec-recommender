"""Pre-specified analysis for the replicate / finer-redundancy ("edge") study.
Written before the edge results were seen. Same model, thresholds and baselines as the main study.

Data: results_full.csv (1,200 runs, 1 replicate) + results_edge.csv (high fidelity; 6 configs x
redundancy 1-5 x 3 replicates in total, incl. the rep-0 runs already in results_full).
Design space evaluated: 6 configs {RS,Fountain,Aeon} x {low, medium} x redundancy {1,2,3,4,5,10,30}.
Metric with replicates: expected density of a design in a channel = rho x (fraction of replicates that decoded).
Oracle = max expected density over designs in that channel.
Fixed fidelity-aware baseline = densest design with >= 95% pooled success on the OTHER 11 high-fidelity channels.
Model: XGBoost (same hyperparameters), trained on all runs from other channels (GroupKFold by channel, 6 folds).
"""
import sys, json, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

full = pd.read_csv('results_full.csv'); edge = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'results_edge.csv')
df = pd.concat([full, edge], ignore_index=True).drop_duplicates('job_id')
df['code_rate'] = df.groupby('codec_config').code_rate.transform(lambda s: s.fillna(s.median()))
df['density'] = df.code_rate / df.initial_coverage
df['channel'] = df.fidelity + '|sd' + df.sequencing_depth.astype(str) + '|age' + df.aging_halflives.astype(str)
X = pd.DataFrame({'low_fidelity': (df.fidelity == 'low').astype(int), 'sequencing_depth': df.sequencing_depth,
                  'aging_halflives': df.aging_halflives, 'physical_redundancy': df.initial_coverage, 'code_rate': df.code_rate})
for f in sorted(df.codec.unique()): X['fam_' + f] = (df.codec == f).astype(int)
y = df.success.values
P = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, eval_metric='logloss')
oof = np.zeros(len(df))
for tr, te in GroupKFold(6).split(X, y, df.channel):
    oof[te] = xgb.XGBClassifier(**P).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
df['p'] = oof
hi = (df.fidelity == 'high').values
out = {'n_runs_total': len(df), 'n_runs_edge': len(edge),
       'auc_all': roc_auc_score(y, oof), 'auc_high': roc_auc_score(y[hi], oof[hi]),
       'brier_high': brier_score_loss(y[hi], oof[hi])}

KEEP = ['RS_low', 'RS_medium', 'Fountain_low', 'Fountain_medium', 'Aeon_low', 'Aeon_medium']
H = df[hi & df.codec_config.isin(KEEP)]
D = H.groupby(['channel', 'codec_config', 'initial_coverage'], as_index=False).agg(
    sr=('success', 'mean'), n=('success', 'size'), rho=('density', 'first'), p=('p', 'mean'))
D['exp_density'] = D.rho * D.sr
out['replicates_per_design'] = D.n.value_counts().to_dict()
chs = sorted(D.channel.unique()); rows = []
for c in chs:
    d = D[D.channel == c]; orc = d.exp_density.max()
    tr = H[H.channel != c].groupby(['codec_config', 'initial_coverage']).agg(sr=('success', 'mean'), rho=('density', 'first')).reset_index()
    avail = set(zip(d.codec_config, d.initial_coverage))
    tr = tr[[(a, b) in avail for a, b in zip(tr.codec_config, tr.initial_coverage)]]   # only matters for partial data
    fa = tr[tr.sr >= 0.95].sort_values('rho', ascending=False).iloc[0]
    fa_row = d[(d.codec_config == fa.codec_config) & (d.initial_coverage == fa.initial_coverage)].iloc[0]
    row = {'channel': c, 'oracle': orc, 'fa_pick': f'{fa.codec_config}@{fa.initial_coverage}', 'fa_sr': fa_row.sr, 'fa_density': fa_row.exp_density}
    for t in [0.8, 0.9, 0.95]:
        cand = d[d.p >= t].sort_values(['rho', 'p'], ascending=False)
        if len(cand):
            k = cand.iloc[0]; row[f'ml{t}_pick'] = f'{k.codec_config}@{k.initial_coverage}'; row[f'ml{t}_sr'] = k.sr; row[f'ml{t}_density'] = k.exp_density
        else:
            row[f'ml{t}_pick'] = 'ABSTAIN'; row[f'ml{t}_sr'] = 0.0; row[f'ml{t}_density'] = 0.0
    rows.append(row)
R = pd.DataFrame(rows); R.to_csv('out_edge_per_channel.csv', index=False)
rng = np.random.default_rng(0)
pol = {'fixed_fidelity_aware': ('fa_sr', 'fa_density')}
pol.update({f'ml_tau_{t}': (f'ml{t}_sr', f'ml{t}_density') for t in [0.8, 0.9, 0.95]})
summ = {}
for name, (s, dn) in pol.items():
    e = {'mean_success_rate': R[s].mean(), 'pct_of_oracle': R[dn].sum() / R.oracle.sum()}
    if name != 'fixed_fidelity_aware':
        r = [(lambda q: q[dn].mean() / q.fa_density.mean())(R.iloc[rng.integers(0, len(R), len(R))]) for _ in range(10000)]
        e['ratio_vs_fixed'] = R[dn].mean() / R.fa_density.mean(); e['ci95'] = list(np.percentile(r, [2.5, 97.5]))
    summ[name] = e
out['policies_high_fidelity'] = summ
out['fa_picks'] = R.fa_pick.value_counts().to_dict()
safe = H.groupby(['codec_config', 'initial_coverage']).success.mean().unstack().round(2)
out['pooled_success_high'] = safe.to_dict()
json.dump(out, open('out_edge_summary.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)); print(R.to_string())
