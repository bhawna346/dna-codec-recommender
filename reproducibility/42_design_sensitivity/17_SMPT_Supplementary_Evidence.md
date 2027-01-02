# Supplement: Archived simulation verification

**Manuscript:** When Does Adaptive Redundancy Improve DNA Data Storage Efficiency? An Explainable Machine Learning Study Using Digital Twin Simulations

The independent verifier reads five existing numerical exports from the private repository snapshot (main at 59ebc4575283bab33d0a38fccaa5481ae5cb7a). It does not run the repository’s code, fit its models, or rerun its simulations. File history shows the outputs were uploaded to the repository; the archived folds are reconstructible from the grouping logic, not a stored execution manifest.

## S1. Replicated contrast and inference

Across 12 higher-fidelity channels, the archived nested configuration-to-fixed mean density ratio was 1.7000. Replaying the original order of the seeded paired bootstrap gives 1.3143–2.0714. Replay of the one-sided Monte Carlo paired sign flips gives 0.00360; exact enumeration of signed ranks among nonzero differences reproduces the archived one-sided Wilcoxon value 0.00390625. The independently computed two-sided sign-flip sensitivity in the 20 December audit answers a different question and is not substituted for either value. The three fixed probability-threshold sign-flip values become 0.0864, 0.4706, and 0.4878 after Holm correction; the nested contrast was not in that family. Do not treat the family as prospectively registered.

## S2. Transfer ledger

Both policies had 36 evaluation slots. There were 63 unique jobs, nine shared across identical choices, and zero absent expected job IDs after matching. Use job ID, not the CSV role field: duplicate designs are labelled fixed because that arm is listed first. Observed success: 24/36 fixed and 26/36 adaptive. At the highest aging level the fixed outcomes were 0/12 and adaptive 3/12; nine failed outcomes were shared. Mean realized density: 0.133073 and 0.276312, respectively; ratio 2.076389. The original transfer interval and p-value are intentionally omitted because the transfer script and numeric archive do not establish their calculation.

## S3. Matched common-support sensitivity

Coverage was determined without filtering on success. Use the nominal replicate-zero outcome on a common 42-option grid across 12 channels. Use the same outcome to score both policies when they choose the same option. Select pooled/age/depth/joint rules on inner training folds only, falling back to pooled if necessary under the 0.95 training floor. No tuned action is exported. Mean observed density and recovery respectively: pooled or archived fixed, 0.1996 and 12/12; new non-ML, 0.1830 and 11/12; archived learned choices, 0.3355 and 12/12. The comparison assesses frozen learned choices, not refitted models with equal training information. It is retrospective and not a substitute for a fully matched replicated comparison. No claim of ML necessity or policy equivalence is made.

## S4. Reproduction

The private verification archive contains the verifier, support module, expected output and SHA-256 list. With Python, NumPy 2.3.5 and SciPy 1.17.0, run `python verify_archived.py /path/to/numeric_exports`. Input files: robustness_per_channel.csv, robustness_summary.json, results_transfer.csv, results_full.csv and results_edge.csv. Raw numerical exports remain in the authorized repository. No private repository or data are made public by this package. A complete trial-level audit would require author-confirmed linkage between original held-out predictions, exact grouped split/run provenance, and a balanced set of outcomes; it is not presented as achieved here.
