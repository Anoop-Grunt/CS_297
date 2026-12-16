# Explanation Drift in CFG-Based Malware Classification

## CS298 Project Proposal

**Student:** [Your name]  
**Course:** CS298  
**Date:** December 2026  
**Status:** Preliminary proposal; scope and schedule may be revised with the advisor.

## Title and Abstract

### Title

**Testing Explanation Drift as a Warning Signal for Misclassified Malware in Control-Flow-Graph GNNs**

### Abstract

Graph neural networks (GNNs) can classify malware using control-flow graphs (CFGs), but a benign prediction may not reveal whether the model relied on evidence typical of benign programs. This project asks whether explanation profiles can provide a useful warning when a malicious CFG is changed and the classifier subsequently predicts benign. During the current semester, I obtained the precomputed CIC-DGG-2025 CFG dataset, built a three-layer graph convolutional network (GCN) baseline, and evaluated it on a deterministic held-out split. The model achieved 92.61% accuracy on 379 CFGs. I then tested random removal of undirected CFG edge pairs, measuring prediction flips and gradient-based edge-explanation stability. At 20% removal, about 4% of predictions flipped while top-20 explanation overlap fell to about 64%. An extended experiment generated 83,380 graph variants and found 253 malicious-to-benign flips, but these came from only seven unique source CFGs. A follow-up Integrated Gradients analysis compared fixed-width, 69-dimensional feature-attribution profiles; flipped variants were generally farther from correctly classified benign profiles than benign profiles were from one another. These results are exploratory: graph edits are not executable modifications, and the feature-profile drift from the original malicious samples was nearly zero. In CS298, I propose source-grouped validation, improved graph-independent explanations, comparison against confidence-based baselines, and—if authorized binaries and suitable supervision are available—a carefully validated behavior-preserving pilot.

## Summary of Work Completed

### Goals at the beginning

- Obtain a usable CFG dataset and develop a malware/benign graph-classification baseline.
- Generate explanations for the trained model and understand which CFG regions influence predictions.
- Test whether explanations are stable when graph structure changes.
- Explore whether explanation behavior could flag malicious samples that receive benign predictions.

### Project progression, methods, and milestones

1. **Dataset acquisition and inspection.** The project began with scripts to download and extract CIC-DGG-2025, test whether its pickle files load, and inspect the angr CFG objects. CIC-DGG-2025 provides precomputed CFG pickle files; the dataset is approximately 7.8 GB locally. The source binaries were not modified in this project. The download script contains a time-limited signed URL and is not a reusable dataset-acquisition method; future reproduction should use the official CIC dataset page.
2. **Classifier baseline.** `train_cfg_baseline.py` builds graph data from two included classes: DikeDataset as benign and pe-machine-learning-dataset as malicious. Each node has 64 SHA-1-hashed opcode-count features and five structural features (log block size, log instruction count, log in-degree, log out-degree, and simulated-procedure indicator). The model has three GCN layers, global mean pooling, and a two-class classifier. A logged run attempted 1,539 CFGs, retained 1,261 usable graphs, and used a stratified 70/30 split: 882 training graphs and 379 test graphs. Its best logged test accuracy was 92.61% at epoch 78.
3. **Initial explanations.** `explain_cfg.py` applies Integrated Gradients to selected samples and ranks CFG nodes by attribution. `summarize_explanations.py` groups recognized instruction mnemonics into broad categories and creates node/category plots and a Markdown report. These visualizations are useful for inspecting individual predictions, but attribution is evidence of model reliance, not proof that an instruction is malicious.
4. **Prediction perturbation baseline.** The first perturbation experiment removed random undirected CFG edge pairs from test graphs and recorded changes in prediction and confidence. This established a simple graph-space stress test, not a binary-level attack.
5. **Fixed-split explanation stability study.** `split_saver.py` records a deterministic test split so later experiments can reuse the same 379 CFGs. `cfg_explanation_comparison.py` computes gradient-based edge saliency on clean and perturbed graphs. At 20% edge-pair removal, the saved results show about 3.69% prediction flips, 63.92% top-20 overlap, 58.01% Spearman rank correlation, and 26.89% attribution L1 distance. At 50% removal, top-20 overlap is about 45.24% and attribution distance is about 56.27%, while prediction flips are about 12.14%.
6. **Stronger repeated graph-space stress test.** `perturbation_split.py` evaluates edge removal from 1% to 90%, with five random repeats per rate. It shows rising prediction instability as graphs fragment. At 90% removal, about 31.77% of predictions flip, but the mean largest connected component contains only about 6.5% of nodes; malware-to-benign flips remain rare. This suggests that many flips at the strongest rates accompany severe graph destruction.
7. **More variants and a refined comparison.** `perturbation_split-extended.py` increases to 20 repeats per rate and saves the graph tensors and explanation metrics for malicious-to-benign flips. Across 83,380 total variant evaluations it records 253 flip rows, but those rows come from only seven distinct malicious CFGs. `compare_feature_attributions.py` then uses Integrated Gradients to summarize each graph’s attributions over the same 69 input-feature dimensions and compares flipped variants with correctly classified benign references. Its mean Jensen–Shannon distance is about 0.50 for flipped variants versus about 0.20 for benign-to-benign profile comparisons. However, the flipped variants’ profiles remain very close to their own original malicious profiles (mean distance about 0.003). Thus the results suggest class-profile differences, but do not show that *profile drift* itself detects flips.

### Challenges, insights, and current limitations

- **Dataset artifacts versus executable access:** the project works from precomputed CFG pickle files. It does not have a verified workflow for modifying the corresponding executable and regenerating its CFG.
- **Graph-space edits are not semantic-preserving attacks:** deleting edges directly from a CFG does not establish that any executable was changed, remains valid, or preserves behavior. The experiments should be described as synthetic graph-space stress tests.
- **Choosing a comparison across different graphs:** edge IDs refer to graph-specific node numbering, so cross-graph edge-attribution cosine and distance are not meaningful benignness measures. Fixed-width input-feature profiles avoid that indexing problem, but the opcode bins are hashed and can collide.
- **Variants are not independent samples:** 253 successful flip rows arise from only seven source CFGs. Results must be summarized and evaluated by source CFG, not by treating every random repeat as an independent example.
- **The current evidence is mixed:** edge explanations change under perturbation, and flipped variants’ feature profiles are often unlike benign references; yet the feature-attribution profiles barely move from each original malicious profile. This points to a need to separate class-specific profile differences from within-sample explanation drift.
- **Evaluation rigor:** the selected training checkpoint was chosen using test accuracy in the baseline script. A stronger continuation should use a validation set for checkpoint selection and preserve a separate final test set. Multiple model seeds and source-grouped uncertainty estimates are also needed.

## Proposed Continuation

### Research question

**Can graph-independent explanation summaries detect suspicious cases where a malicious CFG is classified as benign under controlled perturbation, beyond model confidence and simple structural measurements?**

### Preliminary weekly deliverables

| Week | Planned work | Deliverable |
|---|---|---|
| 1 | Review the project scope and current evidence with the advisor; audit scripts, data splits, and saved outputs. | Agreed protocol and reproducibility checklist. |
| 2 | Re-establish clean baseline metrics; document class-wise performance, confidence, and checkpoint-selection limitations. | Baseline metrics table and error analysis. |
| 3 | Refine graph-independent explanation representations: signed and absolute feature attribution, normalized profiles, and interpretable structural summaries. | Explanation feature specification. |
| 4 | Verify Integrated Gradients implementation, baselines, normalization, and cross-graph distance measures. | Validated analysis code and unit/smoke tests. |
| 5 | Re-run controlled graph-space perturbations with fixed seeds and source-level grouping; retain per-source results. | Reproducible variant dataset and run metadata. |
| 6 | Compare flipped variants with correctly classified benign CFGs and unflipped malicious CFGs. Compare with confidence, margin, and graph-structure baselines. | Initial detection-comparison figures and metrics. |
| 7 | Conduct source-grouped validation and uncertainty analysis; test sensitivity to perturbation level and explanation settings. | Source-level robustness analysis. |
| 8 | With advisor approval, assess access to original binaries, transformation feasibility, and safe validation requirements. If infeasible, retain an explicitly graph-space scope. | Documented feasibility and scope decision. |
| 9 | If authorized data and supervision are available, conduct a small, carefully validated behavior-preserving pilot; otherwise expand graph-space controls and negative comparisons. | Pilot report or expanded controlled-stress-test results. |
| 10 | Analyze false positives, false negatives, source-sample concentration, and whether explanations add value over confidence. | Error analysis and ablation results. |
| 11 | Consolidate methods, limitations, and findings; prepare reproducibility materials. | Full report draft and final figures. |
| 12 | Revise with advisor feedback and present the work. | Final CS298 report and presentation. |

This schedule is provisional and may change with advisor feedback. The project can produce a useful CS298 result even if original executable access is unavailable, provided conclusions remain limited to graph-space perturbations.

## References

1. H. Shokouhinejad, G. Higgins, R. Razavi-Far, H. Mohammadian, and A. A. Ghorbani, “On the Consistency of GNN Explanations for Malware Detection,” *Information Sciences*, vol. 721, 2025, article 122603. [https://doi.org/10.1016/j.ins.2025.122603](https://doi.org/10.1016/j.ins.2025.122603)
2. Canadian Institute for Cybersecurity, “CIC Dynamically Generated Graphs for Malware Analysis (CIC-DGG-2025),” dataset documentation. [https://www.unb.ca/cic/datasets/cic-dgg-2025.html](https://www.unb.ca/cic/datasets/cic-dgg-2025.html)
3. J. Li, M. Pang, Y. Dong, J. Jia, and B. Wang, “Graph Neural Network Explanations are Fragile,” in *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235, 2024, pp. 28551–28567. [https://proceedings.mlr.press/v235/li24bd.html](https://proceedings.mlr.press/v235/li24bd.html)
4. D. Zapzalka, S. Salem, and D. Mohaisen, “Semantics-Preserving Node Injection Attacks Against GNN-Based ACFG Malware Classifiers,” *IEEE Transactions on Dependable and Secure Computing*, vol. 22, no. 1, 2025, pp. 549–560. [https://doi.org/10.1109/TDSC.2024.3409410](https://doi.org/10.1109/TDSC.2024.3409410)
5. H. Peng et al., “Evading Control Flow Graph Based GNN Malware Detectors via Active Opcode Insertion Method with Maliciousness Preserving,” *Scientific Reports*, vol. 15, 2025, article 9174. [https://doi.org/10.1038/s41598-025-92023-7](https://doi.org/10.1038/s41598-025-92023-7)
6. M. Sundararajan, A. Taly, and Q. Yan, “Axiomatic Attribution for Deep Networks,” in *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70, 2017, pp. 3319–3328. [https://proceedings.mlr.press/v70/sundararajan17a.html](https://proceedings.mlr.press/v70/sundararajan17a.html)
