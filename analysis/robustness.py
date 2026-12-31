"""Robustness analyses for the replicate study (reviewer-proofing).
1) Nested threshold: tau chosen on training channels only (inner CV), so no threshold is picked after seeing test results.
2) Simpler alternatives: logistic-regression success model; an aging-aware lookup rule (no ML).
3) Calibration of the success model (ECE, reliability bins).
4) Paired tests over channels (Wilcoxon signed-rank, sign-flip permutation) + Holm correction for the 3 fixed thresholds.
Outer loop: leave-one-high-fidelity-channel-out; training data = all runs from the other 23 channels.
"""
import json, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import wilcoxon

full = pd.read_csv('results_full.csv'); edge = pd.read_csv('results_edge.csv')
df = pd.concat([full, edge], ignore_index=True).drop_duplicates('job_id')
df['code_rate'] = df.groupby('codec_config').code_rate.transform(lambda s: s.fillna(s.median()))
df['density'] = df.code_rate / df.initial_coverage
df['channel'] = df.fidelity + '|sd' + df.sequencing_depth.astype(str) + '|age' + df.aging_halflives.astype(str)
def feats(d, lr=False):
    X = pd.DataFrame({'low_fidelity': (d.fidelity == 'low').astype(int), 'sequencing_depth': d.sequencing_depth,
                      'aging_halflives': d.aging_halflives, 'physical_redundancy': d.initial_coverage, 'code_rate': d.code_rate})
    if lr: X['log_redundancy'] = np.log(d.initial_coverage)
    for f in ['DNA-Aeon', 'DNA-Fountain', 'DNA-RS', 'Yin-Yang']: X['fam_' + f] = (d.codec == f).astype(int)
    return X
P = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, eval_metric='logloss')
def model(kind):
    return xgb.XGBClassifier(**P) if kind == 'xgb' else make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
KEEP = ['RS_low', 'RS_medium', 'Fountain_low', 'Fountain_medium', 'Aeon_low', 'Aeon_medium']
TAUS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

def design_table(d, p):
    h = d.assign(p=p)
    h = h[(h.fidelity == 'high') & h.codec_config.isin(KEEP)]
    return h.groupby(['channel', 'codec_config', 'initial_coverage'], as_index=False).agg(
        sr=('success', 'mean'), rho=('density', 'first'), p=('p', 'mean'), aging=('aging_halflives', 'first'))

def pick(dc, tau):
    c = dc[dc.p >= tau].sort_values(['rho', 'p'], ascending=False)
    return (c.iloc[0].sr, c.iloc[0].rho * c.iloc[0].sr, f'{c.iloc[0].codec_config}@{c.iloc[0].initial_coverage}') if len(c) else (0.0, 0.0, 'ABSTAIN')

def fixed_rule(train_tab, dc):
    t = train_tab.groupby(['codec_config', 'initial_coverage']).agg(sr=('sr', 'mean'), rho=('rho', 'first')).reset_index()
    t = t[t.sr >= 0.95].sort_values('rho', ascending=False)
    k = t.iloc[0]; r = dc[(dc.codec_config == k.codec_config) & (dc.initial_coverage == k.initial_coverage)].iloc[0]
    return r.sr, r.rho * r.sr, f'{k.codec_config}@{k.initial_coverage}'

high_chs = sorted(df[df.fidelity == 'high'].channel.unique())
rows = []; calib = {'xgb': [], 'lr': []}
inner_rows = []   # saved at the end for auditing; never feeds back into any result
for test in high_chs:
    tr = df[df.channel != test]; te = df[df.channel == test]
    # true per-design outcomes for all channels (used for the no-ML rules; only training channels are read)
    truth = design_table(df, np.zeros(len(df)))
    tr_truth = truth[truth.channel != test]
    dc_true = truth[truth.channel == test]
    row = {'channel': test, 'oracle': (dc_true.rho * dc_true.sr).max()}
    # fixed, fidelity-aware
    row['fixed_sr'], row['fixed_dens'], row['fixed_pick'] = fixed_rule(tr_truth, dc_true)
    # aging-aware lookup (no ML): same rule on training channels with the same aging level
    same = tr_truth[tr_truth.aging == dc_true.aging.iloc[0]]
    row['lookup_sr'], row['lookup_dens'], row['lookup_pick'] = fixed_rule(same, dc_true)
    for kind in ['xgb', 'lr']:
        # inner CV on training channels -> OOF probabilities -> choose tau
        Xtr = feats(tr, kind == 'lr'); ytr = tr.success.values; inner = np.zeros(len(tr))
        for k_, (a, b) in enumerate(GroupKFold(5).split(Xtr, ytr, tr.channel)):
            inner[b] = model(kind).fit(Xtr.iloc[a], ytr[a]).predict_proba(Xtr.iloc[b])[:, 1]
            inner_rows.append(pd.DataFrame({'outer_test_channel': test, 'model': kind, 'inner_fold': k_,
                                            'job_id': tr.job_id.values[b], 'channel': tr.channel.values[b],
                                            'success': ytr[b], 'oof_prob': inner[b]}))
        itab = design_table(tr, inner)
        best_tau, best_val = None, -1
        for tau in TAUS:
            res = [pick(g, tau) for _, g in itab.groupby('channel')]
            sr = np.mean([r[0] for r in res]); dens = np.mean([r[1] for r in res])
            if sr >= 0.95 and dens > best_val: best_tau, best_val = tau, dens
        if best_tau is None: best_tau = 0.95
        m = model(kind).fit(Xtr, ytr); pte = m.predict_proba(feats(te, kind == 'lr'))[:, 1]
        dc = design_table(te, pte)
        calib[kind] += list(zip(pte[(te.fidelity == 'high').values], te.success.values[(te.fidelity == 'high').values]))
        row[f'{kind}_tau'] = best_tau
        row[f'{kind}_nested_sr'], row[f'{kind}_nested_dens'], row[f'{kind}_nested_pick'] = pick(dc, best_tau)
        for tau in [0.8, 0.9, 0.95]:
            row[f'{kind}_{tau}_sr'], row[f'{kind}_{tau}_dens'], _ = pick(dc, tau)
    rows.append(row); print(test, row['xgb_tau'], row['xgb_nested_pick'], row['lookup_pick'], flush=True)

R = pd.DataFrame(rows); R.to_csv('robustness_per_channel.csv', index=False)
# Audit trail: every inner out-of-fold prediction and the fold each job belonged to (outer fold = held-out channel).
pd.concat(inner_rows, ignore_index=True).to_csv('robustness_inner_predictions.csv', index=False, float_format='%.6f')
orc = R.oracle.sum(); rng = np.random.default_rng(0); out = {}
def summarize(col_sr, col_d):
    r = [R.iloc[i][col_d].mean() if False else None for i in []]
    boot = [(lambda q: q[col_d].mean() / q.fixed_dens.mean())(R.iloc[rng.integers(0, len(R), len(R))]) for _ in range(10000)]
    diff = R[col_d] - R.fixed_dens
    w = wilcoxon(diff, zero_method='zsplit', alternative='greater') if (diff != 0).any() else None
    # sign-flip permutation test (one-sided)
    obs = diff.mean(); flips = rng.choice([-1, 1], size=(20000, len(diff)))
    perm_p = float(((flips * diff.values).mean(1) >= obs).mean())
    return {'mean_success': R[col_sr].mean(), 'pct_oracle': R[col_d].sum() / orc, 'ratio_vs_fixed': R[col_d].mean() / R.fixed_dens.mean(),
            'ci95': list(np.percentile(boot, [2.5, 97.5])), 'wilcoxon_p': (float(w.pvalue) if w else None), 'perm_p': perm_p,
            'channels_better': int((diff > 1e-12).sum()), 'channels_worse': int((diff < -1e-12).sum())}
out['fixed'] = {'mean_success': R.fixed_sr.mean(), 'pct_oracle': R.fixed_dens.sum() / orc}
out['lookup_aging_aware'] = summarize('lookup_sr', 'lookup_dens')
for kind in ['xgb', 'lr']:
    out[f'{kind}_nested'] = summarize(f'{kind}_nested_sr', f'{kind}_nested_dens'); out[f'{kind}_nested']['taus'] = R[f'{kind}_tau'].value_counts().to_dict()
    for tau in [0.8, 0.9, 0.95]: out[f'{kind}_{tau}'] = summarize(f'{kind}_{tau}_sr', f'{kind}_{tau}_dens')
# Holm correction over the 3 fixed thresholds for xgb (permutation p)
ps = sorted([(out[f'xgb_{t}']['perm_p'], t) for t in [0.8, 0.9, 0.95]])
holm = {}; running = 0
for i, (p, t) in enumerate(ps):
    running = max(running, min(1.0, p * (3 - i))); holm[str(t)] = running
out['xgb_holm_adjusted_perm_p'] = holm
# calibration
for kind in ['xgb', 'lr']:
    a = np.array(calib[kind]); p, y = a[:, 0], a[:, 1]; bins = np.linspace(0, 1, 11); ece = 0; tab = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum(): ece += m.mean() * abs(p[m].mean() - y[m].mean()); tab.append([round(lo, 1), int(m.sum()), round(p[m].mean(), 3), round(y[m].mean(), 3)])
    out[f'calibration_{kind}'] = {'ECE': ece, 'bins[lo,n,mean_pred,obs_rate]': tab}
json.dump(out, open('robustness_summary.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
