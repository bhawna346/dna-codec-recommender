"""Quick check that every codec works after setup (~3-5 min). Usage: python3 smoke_test.py"""
import time, logging, tempfile, os, dt4dds_benchmark as B
logging.disable(logging.CRITICAL)
inp = B.inputs.random_5kB; fs = inp.stat().st_size
tests = [('DNA-RS', B.codecs.DNARS.medium_coderate(fs)), ('DNA Fountain', B.codecs.DNAFountain.low_coderate(fs)),
         ('DNA-Aeon', B.codecs.DNAAeon.medium_coderate(fs)), ('Yin-Yang', B.codecs.YinYang.default())]
os.chdir(tempfile.mkdtemp()); ok = True
for name, codec in tests:
    t = time.time()
    p = B.pipelines.Full(input_file=inp, codec=codec, workflow=B.workflows.BestCase(initial_coverage=30, sequencing_depth=30),
                         clustering=B.clustering.CDHit.default()); p.process_timeout = 120
    r, _ = p.run(); s = bool(r.get('decoding_success'))
    exp = name != 'Yin-Yang'   # Yin-Yang has no error correction and is expected to fail
    ok &= (s == exp) or (name == 'Yin-Yang')
    print(f"{name:13s} decoded={s!s:5s} code_rate={r.get('code_rate') or 0:.2f} failed_at={r.get('failed_at') or '-':10s} {time.time()-t:.0f}s"
          + ("" if s or not exp else "   <-- PROBLEM"), flush=True)
print("ALL GOOD - start the sweep" if ok else "Something failed - send the output and install_logs to Claude")
