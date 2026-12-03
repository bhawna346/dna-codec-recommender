"""Train channel-aware codec recommender on sweep results; leave-channel-out evaluation; SHAP; failure taxonomy."""
import sys, json, numpy as np, pandas as pd, xgboost as xgb, shap, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
IN = sys.argv[1] if len(sys.argv)>1 else 'results_full.csv'
OUT = sys.argv[2] if len(sys.argv)>2 else 'out_full'; import os; os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(IN)
df['code_rate'] = df.groupby('codec_config')['code_rate'].transform(lambda s: s.fillna(s.median()))
# information density per physical copy (bits / synthesized nt incl. redundancy) -- proportional to EB/g
df['density'] = df['code_rate'] / df['initial_coverage']
df['channel'] = df['fidelity'] + '|sd' + df['sequencing_depth'].astype(str) + '|age' + df['aging_halflives'].astype(str)
X = pd.DataFrame({
  'low_fidelity': (df.fidelity=='low').astype(int), 'sequencing_depth': df.sequencing_depth,
  'aging_halflives': df.aging_halflives, 'physical_redundancy': df.initial_coverage,
  'code_rate': df.code_rate})
for fam in sorted(df.codec.unique()): X['fam_'+fam.replace('DNA-','').replace('-','')] = (df.codec==fam).astype(int)
y = df.success.values; groups = df.channel.values
params = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, eval_metric='logloss')
oof = np.zeros(len(df)); n_splits = min(6, df.channel.nunique()); df['fold'] = -1
for k, (tr, te) in enumerate(GroupKFold(n_splits).split(X, y, groups)):
    m = xgb.XGBClassifier(**params).fit(X.iloc[tr], y[tr]); oof[te] = m.predict_proba(X.iloc[te])[:,1]
    df.loc[df.index[te], 'fold'] = k
df['p_success'] = oof
res = {'n_runs': len(df), 'n_channels': int(df.channel.nunique()), 'success_rate_overall': float(y.mean()),
       'oof_auc': float(roc_auc_score(y, oof)), 'oof_brier': float(brier_score_loss(y, oof))}
# --- recommender evaluation, per held-out channel ---
# static baseline: one fixed design (codec config + redundancy) chosen on ALL channels as densest config with >=95% success
# (optimistic for the baseline because it sees every channel)
def pick_static(train):
    g = train.groupby(['codec_config','initial_coverage']).agg(sr=('success','mean'), dens=('density','mean')).reset_index()
    cand = g[g.sr>=0.95].sort_values('dens', ascending=False)
    return cand.iloc[0] if len(cand) else g.sort_values(['sr','dens'], ascending=False).iloc[0]
statics = {k: pick_static(df[df.fold!=k]) for k in df.fold.unique()}
res['static_baseline_per_fold'] = {int(k): f"{v.codec_config}@{v.initial_coverage}x (train success {v.sr:.2f})" for k,v in statics.items()}
# average replicates: one row per (channel, design); success = fraction of replicates that decoded
E = df.groupby(['channel','fold','codec','codec_config','initial_coverage'], as_index=False).agg(
    success=('success','mean'), density=('density','first'), p_success=('p_success','mean'))
res['n_replicates_max'] = int(df.groupby(['channel','codec_config','initial_coverage']).size().max())
rows = []
for ch, d in E.groupby('channel'):
    static = statics[d.fold.iloc[0]]
    if not ((d.codec_config==static.codec_config)&(d.initial_coverage==static.initial_coverage)).any(): continue
    ok = d[d.success>=0.999]
    oracle = ok.density.max() if len(ok) else 0.0
    s = d[(d.codec_config==static.codec_config)&(d.initial_coverage==static.initial_coverage)].iloc[0]
    out = {'channel': ch, 'oracle_density': oracle, 'static_success': s.success, 'static_density': s.density*s.success}
    for thr in [0.8, 0.9, 0.95]:
        c = d[d.p_success>=thr]
        pick = c.sort_values(['density','p_success'], ascending=False).iloc[0] if len(c) else d.sort_values('p_success', ascending=False).iloc[0]
        out[f'ml{int(thr*100)}_success'] = pick.success; out[f'ml{int(thr*100)}_density'] = pick.density*pick.success
        out[f'ml{int(thr*100)}_pick'] = f"{pick.codec_config}@{pick.initial_coverage}"
    rows.append(out)
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/recommender_per_channel.csv', index=False)
summ = {'static': {'success_rate': R.static_success.mean(), 'mean_density': R.static_density.mean()},
        'oracle': {'mean_density': R.oracle_density.mean()}}
for thr in [80, 90, 95]:
    summ[f'ml_p>={thr/100}'] = {'success_rate': R[f'ml{thr}_success'].mean(), 'mean_density': R[f'ml{thr}_density'].mean(),
        'pct_of_oracle': R[f'ml{thr}_density'].sum()/R.oracle_density.sum()}
summ['static']['pct_of_oracle'] = R.static_density.sum()/R.oracle_density.sum()
res['recommender'] = summ
# --- codec ranking changes across channels (RQ1) ---
best = E[E.success>=0.999].sort_values('density', ascending=False).groupby('channel').head(1)
res['best_codec_family_counts'] = best.codec.value_counts().to_dict()
res['success_by_codec_fidelity'] = df.groupby(['codec_config','fidelity']).success.mean().unstack().round(2).to_dict()
# --- failure taxonomy (RQ4) ---
res['failure_stage_counts'] = df[df.success==0].groupby(['codec','failed_at']).size().unstack(fill_value=0).to_dict()
# --- SHAP on full model ---
m = xgb.XGBClassifier(**params).fit(X, y)
sv = shap.TreeExplainer(m).shap_values(X)
imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
res['shap_mean_abs'] = imp.round(4).to_dict()
plt.figure(); shap.summary_plot(sv, X, show=False); plt.tight_layout(); plt.savefig(f'{OUT}/shap_summary.png', dpi=160); plt.close()
# heatmap of success
pv = df.pivot_table(index='codec_config', columns=['fidelity','initial_coverage'], values='success', aggfunc='mean')
fig, ax = plt.subplots(figsize=(10,3.6)); im = ax.imshow(pv.values, cmap='viridis', vmin=0, vmax=1, aspect='auto')
ax.set_yticks(range(len(pv.index)), pv.index); ax.set_xticks(range(pv.shape[1]), [f"{a}\n{b}x" for a,b in pv.columns], fontsize=7)
ax.set_title('Decoding success rate by codec config, channel fidelity and physical redundancy'); fig.colorbar(im, label='success rate')
plt.tight_layout(); plt.savefig(f'{OUT}/success_heatmap.png', dpi=160); plt.close()
mx = E.groupby('channel').p_success.max(); solv = R.set_index('channel').oracle_density > 0
res['abstention'] = {f'tau_{t}': {'abstain_on_unsolvable': float((mx[~solv.reindex(mx.index).values] < t).mean()) if (~solv).any() else None,
                                  'abstain_on_solvable': float((mx[solv.reindex(mx.index).values] < t).mean())} for t in [0.8,0.9,0.95]}
S = R[R.oracle_density>0].reset_index(drop=True); rng = np.random.default_rng(0); boot = {}
for k in ['ml80','ml90','ml95']:
    r = [ (lambda s_: s_[f'{k}_density'].mean()/max(s_.static_density.mean(),1e-12))(S.iloc[rng.integers(0,len(S),len(S))]) for _ in range(5000)]
    boot[k] = {'ratio_vs_static': float(S[f'{k}_density'].mean()/max(S.static_density.mean(),1e-12)), 'ci95': [float(x) for x in np.percentile(r,[2.5,97.5])]}
res['bootstrap_density_ratio'] = boot
hi = (df.fidelity=='high').values
res['oof_auc_high_fidelity_only'] = float(roc_auc_score(y[hi], oof[hi])) if len(set(y[hi]))>1 else None
json.dump(res, open(f'{OUT}/summary.json','w'), indent=2, default=float)
print(json.dumps(res, indent=2, default=float))
