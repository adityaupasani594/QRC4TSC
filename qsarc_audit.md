# QSARC research audit

Current V2 uses seed 42 only; V1 uses five seeds. V2 wins/ties/loses 6/2/6 versus V1. These are descriptive comparisons, not controlled evidence. Five-qubit configurations outperform six-qubit configurations on several ablation datasets.

## Proposed experiment
Compare reset and persistent statevector variants using identical random weights, period branches, readout dimensions and hyperparameter budgets. The supplied subclass retains the state across timesteps in persistent mode and resets to |0> in reset mode. Both retain classical feedback. This is an ideal simulator experiment, not a hardware implementation; exact readout without backaction is an assumption. Persistent unitary evolution alone does not guarantee fading memory.

Use fixed-length UCR data initially. Extract periods separately within each training fold; refit on full training set after selection. Tune scaling, regularization, leak and observable choice using training folds only. Use seeds 42, 43, 44, 45, 46 for paired evaluation, record per-seed metrics and timing. Do not select architectures based on the official test results; the existing 14 datasets are exploratory because results have already been inspected. Reserve additional datasets for confirmation. Compare with classical SARC and a matched-dimensional classical random-feature reservoir. Include QFT vs FFT period extraction equivalence as a sanity check, not a speedup claim.

## Other issues
- run.py normalization divides by zero for all-zero channels; guard denominator and validate finite inputs.
- benchmark.py computes periods before CV, allowing validation inputs to affect features.
- Ridge regularization changes feature extraction only; cache trajectories across regularization values.
- Finite shots in FreqRes.py are Gaussian approximations, not actual joint circuit sampling.
- Variable-length padding is masked after recurrence, so padding can affect later valid states; exclude variable-length data until corrected.
- For two qubits, the circular CZ loop applies the same CZ twice, cancelling it.

## Status
Prototype syntax checked only. No UCR experiments run. GitHub branch creation denied (403); no remote changes made.
