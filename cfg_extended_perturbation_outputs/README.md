# Extended random CFG perturbation results

This is a graph-space stress test using random undirected CFG-edge removal.
It does not modify executable files or establish semantic equivalence.

- Checkpoint: `cfg_gcn_requested_all_usable_1261_epochs_100_best.pt`
- Fixed test split: `cfg_test_split_paths.csv`
- Perturbation repeats per CFG/rate: 20
- Rates: 1%, 5%, 10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%
- Correctly classified benign explanation references: 119
- Initially correctly detected malicious CFGs: 232
- Successful malicious-to-benign variant rows: 253
- Unique malicious CFGs with at least one successful flip: 7

For each flipped variant, the script saves the graph tensors and records:
prediction scores, explanation drift from the original malicious-target
explanation, and similarities/distances to the genuine-benign reference
explanations. Variants from the same original CFG are correlated and should not
be treated as independent samples. This analysis does not show detection of
real executable modifications.
