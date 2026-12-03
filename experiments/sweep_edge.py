"""Full sweep: codec config x simulated channel (dt4dds digital twin), CD-HIT clustering, replicates.
CPU only. Resumable: rerun the same command after a crash or Colab disconnect and it continues.
Usage: python3 sweep_full.py OUT.csv [REPS=2] [TIMEOUT_S=60] [WORKERS=all cores]"""
import csv, itertools, os, sys, time, logging, random, tempfile, multiprocessing as mp
OUT = sys.argv[1] if len(sys.argv) > 1 else 'results_full.csv'
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
TIMEOUT = int(sys.argv[3]) if len(sys.argv) > 3 else 60
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else (os.cpu_count() or 2)
FIELDS = ['job_id','codec','codec_config','fidelity','initial_coverage','sequencing_depth','aging_halflives','rep',
          'success','failed_at','code_rate','n_sequences','sequence_length','runtime_s','decode_s']

CODECS_ALL = {  # name -> (family, factory)
 'RS_low':('DNA-RS','low_coderate'), 'RS_medium':('DNA-RS','medium_coderate'), 'RS_high':('DNA-RS','high_coderate'),
 'Fountain_low':('DNA-Fountain','low_coderate'), 'Fountain_medium':('DNA-Fountain','medium_coderate'), 'Fountain_high':('DNA-Fountain','high_coderate'),
 'Aeon_low':('DNA-Aeon','low_coderate'), 'Aeon_medium':('DNA-Aeon','medium_coderate'), 'Aeon_high':('DNA-Aeon','high_coderate'),
 'YinYang':('Yin-Yang','default'),
}
KEEP = ['RS_low','RS_medium','Fountain_low','Fountain_medium','Aeon_low','Aeon_medium']
CODECS = {k: v for k, v in CODECS_ALL.items() if k in KEEP}
GRID = dict(fidelity=['high'], initial_coverage=[1,2,3,4,5], sequencing_depth=[5,10,20,30], aging_halflives=[0,1,2])
EXISTING = set()
import csv as _csv
if os.path.exists('results_full.csv'):
    with open('results_full.csv') as _f: EXISTING = {r['job_id'] for r in _csv.DictReader(_f)}

def jobs():
    out = []
    for c in CODECS:
        for f,ic,sd,ah in itertools.product(*GRID.values()):
            for r in range(REPS):
                if f"{c}|{f}|{ic}|{sd}|{ah}|{r}" in EXISTING: continue
                out.append(dict(job_id=f"{c}|{f}|{ic}|{sd}|{ah}|{r}", codec=CODECS[c][0], codec_config=c,
                                fidelity=f, initial_coverage=ic, sequencing_depth=sd, aging_halflives=ah, rep=r))
    return out

def run(job):
    import dt4dds_benchmark as B
    logging.disable(logging.CRITICAL)
    d = tempfile.mkdtemp(); os.chdir(d)
    inp = B.inputs.random_5kB; fs = inp.stat().st_size
    fam, fac = CODECS[job['codec_config']]
    cls = {'DNA-RS':B.codecs.DNARS, 'DNA-Fountain':B.codecs.DNAFountain, 'Yin-Yang':B.codecs.YinYang, 'DNA-Aeon':B.codecs.DNAAeon}[fam]
    codec = getattr(cls, fac)(fs) if fam != 'Yin-Yang' else cls.default()
    W = B.workflows.BestCase if job['fidelity']=='high' else B.workflows.WorstCase
    wf = W(initial_coverage=job['initial_coverage'], sequencing_depth=job['sequencing_depth'], aging_halflives=job['aging_halflives'])
    t = time.time()
    try:
        p = B.pipelines.Full(input_file=inp, codec=codec, workflow=wf, clustering=B.clustering.CDHit.default())
        p.process_timeout = TIMEOUT
        res, perf = p.run()
    except Exception as e:
        res, perf = {'completed':False, 'failed_at':'exception:'+type(e).__name__}, []
    dec = next((x['duration'] for x in perf if x.get('identifier')=='decoding'), '')
    row = dict(job, success=int(bool(res.get('decoding_success', False))), failed_at=res.get('failed_at',''),
               code_rate=res.get('code_rate',''), n_sequences=res.get('n_sequences',''), sequence_length=res.get('sequence_length',''),
               runtime_s=round(time.time()-t,2), decode_s=dec)
    import shutil; os.chdir('/'); shutil.rmtree(d, ignore_errors=True)
    return row

if __name__ == '__main__':
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f: done = {r['job_id'] for r in csv.DictReader(f)}
    todo = [j for j in jobs() if j['job_id'] not in done]
    random.Random(0).shuffle(todo)   # shuffle so a partial run still covers the grid evenly
    print(f"{len(done)} done, {len(todo)} to run on {WORKERS} workers, timeout {TIMEOUT}s", flush=True)
    new = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as f, mp.Pool(WORKERS, maxtasksperchild=20) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        for i, row in enumerate(pool.imap_unordered(run, todo), 1):
            w.writerow(row); f.flush()
            if i % 25 == 0: print(i, time.strftime('%X'), flush=True)
