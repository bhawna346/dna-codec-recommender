"""Transfer check (pre-specified): do the designs chosen with the 5 kB model still decode for a 19 kB file?
For each of the 12 high-fidelity channels: the fixed design (RS_medium@5) and the nested recommender's pick
(robustness_per_channel.csv), 3 replicates each, random 19 kB file, CD-HIT, decode timeout 300 s."""
import csv, os, sys, time, logging, tempfile, shutil, random, multiprocessing as mp, pandas as pd
OUT = 'results_transfer.csv'
FIELDS = ['job_id','channel','design','role','sequencing_depth','aging_halflives','rep','success','failed_at','code_rate','runtime_s']
R = pd.read_csv('robustness_per_channel.csv')
def jobs():
    out = []
    for _, r in R.iterrows():
        sd = int(r.channel.split('|sd')[1].split('|')[0]); ah = int(r.channel.split('age')[1])
        designs = {'fixed': r.fixed_pick, 'recommender': r.xgb_nested_pick}
        for role, des in designs.items():
            for rep in range(3):
                out.append(dict(job_id=f'{r.channel}|{des}|{rep}', channel=r.channel, design=des, role=role, sequencing_depth=sd, aging_halflives=ah, rep=rep))
    seen, uniq = set(), []
    for j in out:
        if j['job_id'] in seen: continue
        seen.add(j['job_id']); uniq.append(j)
    return uniq
def run(job):
    import dt4dds_benchmark as B
    logging.disable(logging.CRITICAL)
    d = tempfile.mkdtemp(); os.chdir(d)
    inp = B.inputs.random_19kB; fs = inp.stat().st_size
    cfg, cov = job['design'].split('@'); fam, rate = cfg.split('_')
    cls = {'RS': B.codecs.DNARS, 'Fountain': B.codecs.DNAFountain, 'Aeon': B.codecs.DNAAeon}[fam]
    codec = getattr(cls, f'{rate}_coderate')(fs)
    wf = B.workflows.BestCase(initial_coverage=int(cov), sequencing_depth=job['sequencing_depth'], aging_halflives=job['aging_halflives'])
    t = time.time()
    try:
        p = B.pipelines.Full(input_file=inp, codec=codec, workflow=wf, clustering=B.clustering.CDHit.default()); p.process_timeout = 300
        res, _ = p.run()
    except Exception as e:
        res = {'failed_at': 'exception:' + type(e).__name__}
    os.chdir('/'); shutil.rmtree(d, ignore_errors=True)
    return dict(job, success=int(bool(res.get('decoding_success', False))), failed_at=res.get('failed_at', ''), code_rate=res.get('code_rate', ''), runtime_s=round(time.time() - t, 1))
if __name__ == '__main__':
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f: done = {r['job_id'] for r in csv.DictReader(f)}
    todo = [j for j in jobs() if j['job_id'] not in done]; random.Random(0).shuffle(todo)
    print(len(done), 'done,', len(todo), 'to run', flush=True)
    new = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as f, mp.Pool(2, maxtasksperchild=10) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        for i, row in enumerate(pool.imap_unordered(run, todo), 1):
            w.writerow(row); f.flush(); print(i, row['job_id'], row['success'], row['runtime_s'], flush=True)
