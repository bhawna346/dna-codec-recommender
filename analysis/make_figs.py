import pandas as pd, numpy as np, matplotlib, json
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
O = '../figures/'
full = pd.read_csv('results_full.csv'); edge = pd.read_csv('results_edge.csv')
# Fig 2: success heatmap, high fidelity, pooled main + edge data
df = pd.concat([full, edge]).drop_duplicates('job_id'); h = df[df.fidelity == 'high']
order = ['RS_low','RS_medium','RS_high','Fountain_low','Fountain_medium','Fountain_high','Aeon_low','Aeon_medium','Aeon_high','YinYang']
names = {'RS_low':'DNA-RS 0.50','RS_medium':'DNA-RS 1.00','RS_high':'DNA-RS 1.50','Fountain_low':'Fountain 0.50','Fountain_medium':'Fountain 1.00',
         'Fountain_high':'Fountain 1.50','Aeon_low':'Aeon 0.50','Aeon_medium':'Aeon 1.01','Aeon_high':'Aeon 1.50','YinYang':'Yin-Yang 1.87'}
cov = [1,2,3,4,5,10,30]
pv = h.pivot_table(index='codec_config', columns='initial_coverage', values='success', aggfunc='mean').reindex(index=order, columns=cov)
fig, ax = plt.subplots(figsize=(3.45, 2.5))
cm = matplotlib.colormaps['Blues'].copy(); cm.set_bad('0.92')
im = ax.imshow(np.ma.masked_invalid(pv.values), cmap=cm, vmin=0, vmax=1, aspect='auto')
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        v = pv.values[i, j]
        ax.text(j, i, '–' if np.isnan(v) else f'{v:.2f}'.lstrip('0') if v < 1 else '1', ha='center', va='center', fontsize=6, color='white' if (not np.isnan(v) and v > 0.6) else 'black')
ax.set_yticks(range(len(order)), [names[o] for o in order], fontsize=6.5)
ax.set_xticks(range(len(cov)), [f'{c}' for c in cov], fontsize=7); ax.set_xlabel('Physical redundancy (copies per sequence)')
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=6); cb.set_label('Decode rate', fontsize=7)
fig.tight_layout(pad=0.2); fig.savefig(O + 'fig_success.pdf'); plt.close(fig)
# Fig 3: mean |SHAP|
s = json.load(open('out_full/summary.json'))['shap_mean_abs']
lab = {'low_fidelity':'Low-fidelity workflow','physical_redundancy':'Physical redundancy','code_rate':'Code rate','aging_halflives':'Aging half-lives',
       'fam_RS':'Codec: DNA-RS','sequencing_depth':'Sequencing depth','fam_Fountain':'Codec: DNA Fountain','fam_Aeon':'Codec: DNA-Aeon','fam_YinYang':'Codec: Yin-Yang'}
k = list(s.keys())[::-1]
fig, ax = plt.subplots(figsize=(3.45, 1.9))
ax.barh([lab.get(x, x) for x in k], [s[x] for x in k], color='0.55', height=0.6)
for y, x in enumerate(k): ax.text(s[x] + 0.04, y, f'{s[x]:.2f}', va='center', fontsize=6.5)
ax.set_xlabel('Mean |SHAP value| (log-odds)'); ax.spines[['top','right']].set_visible(False); ax.tick_params(axis='y', labelsize=7)
ax.set_xlim(0, max(s.values()) * 1.15)
fig.tight_layout(pad=0.2); fig.savefig(O + 'fig_shap.pdf'); plt.close(fig)
# Fig 4: per-channel expected density, fixed vs nested recommender vs oracle
R = pd.read_csv('robustness_per_channel.csv')
lab_ch = R.channel.str.replace('high|', '', regex=False).str.replace('|', ', ', regex=False).str.replace('sd', 'depth ').str.replace('age', 'aging ')
R = R.assign(lab=lab_ch).sort_values(['oracle'], ascending=True).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(3.45, 2.8)); y = np.arange(len(R))
ax.hlines(y, R.fixed_dens, R.xgb_nested_dens, color='0.8', lw=1)
ax.plot(R.oracle, y, '|', color='0.3', ms=7, label='Oracle')
ax.plot(R.fixed_dens, y, 'o', mfc='white', mec='0.35', ms=4, label='Fixed design')
ax.plot(R.xgb_nested_dens, y, 'o', color='#1f5fa8', ms=4, label='Recommender')
ax.set_yticks(y, R.lab, fontsize=6.5); ax.set_xlabel('Expected density (bits per synthesised nt)')
ax.spines[['top','right']].set_visible(False); ax.legend(fontsize=6, frameon=False, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=3, handletextpad=0.3, columnspacing=0.8)
fig.tight_layout(pad=0.2); fig.savefig(O + 'fig_channels.pdf'); plt.close(fig)
print('ok')
