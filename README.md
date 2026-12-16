# Studying Explanation Drift in CFG-Based Malware Classification

**Student:** Venkat Anoop Karlapudi
**Course:** CS298  
**Date:** December 2026  
**Status:** Preliminary proposal. I expect the scope and schedule to change after I meet with my advisor.

## Title and Abstract

### Title

**Can Explanation Drift Help Flag Misclassified Malware in Control-Flow-Graph GNNs?**

### Abstract

Graph neural networks (GNNs) can classify programs as benign or malicious using control-flow graphs (CFGs). But if a malicious sample is changed and the model calls it benign, the prediction alone does not tell us whether the model is relying on evidence that looks like it came from a benign program. This project asks whether looking at the model’s explanations could help flag those cases. This semester, I used precomputed CFGs from CIC-DGG-2025 to train a three-layer graph convolutional network (GCN). It reached 92.61% accuracy on a held-out set of 379 CFGs. I then removed random pairs of CFG edges and measured how often predictions and explanations changed. At 20% edge removal, about 4% of predictions flipped, while the overlap between the top explanations fell to about 64%. In a larger run, I tested 83,380 graph variants and found 253 malicious-to-benign flips. However, those flips came from only seven original CFGs. I also compared fixed-size Integrated Gradients profiles for flipped variants and correctly classified benign CFGs. The profiles often looked different, but changed very little from each malicious sample’s original profile. These are early results, not proof that explanation drift can detect real attacks. In CS298, I plan to improve the comparison, evaluate it by original sample, and, if I can get authorized binaries and supervision, explore a small behavior-preserving pilot.

## Summary of Work Completed

### What I set out to do

At the start, I wanted to get a CFG dataset working, train a model that could distinguish benign and malicious samples, and see what parts of a graph influenced its predictions. As I learned more about explanation stability, I became interested in a more specific question: could an explanation help identify a malicious sample that the model has started calling benign?

### How the project developed

1. **Getting the data working.** I started by writing scripts to download and extract CIC-DGG-2025, check that the CFG pickle files could be loaded, and inspect what was inside them. CIC-DGG-2025 provides CFGs that were already generated with angr. The copy used for this project takes about 7.8 GB. I did not modify the original program files. The download script has an old, time-limited link, so someone trying to repeat the work should use the official CIC dataset page instead.
2. **Training a baseline model.** In `train_cfg_baseline.py`, I used DikeDataset as the benign class and pe-machine-learning-dataset as the malicious class. Each CFG node is represented by 64 hashed opcode-count features and five basic structural features: block size, instruction count, in-degree, out-degree, and whether angr marked it as a simulated procedure. The model has three GCN layers and combines the node representations with global mean pooling. The training log shows that I started with 1,539 CFGs and kept 1,261 that could be used. I trained on 882 graphs and tested on 379. The best logged test accuracy was 92.61% at epoch 78.
3. **Looking at explanations.** I used `explain_cfg.py` to apply Integrated Gradients to a few examples and rank the CFG nodes that influenced the model’s prediction. Then `summarize_explanations.py` made plots and grouped some instruction mnemonics into broad categories. This was a useful way to inspect individual predictions, but an attribution only says what influenced the model. It does not show that an instruction is malicious.
4. **Trying random graph changes.** My first perturbation experiment removed random undirected pairs of CFG edges and recorded changes in the model’s predictions and confidence. This gave me a basic stress test, but it changed graph data directly rather than changing an executable.
5. **Comparing prediction and explanation stability.** I saved a deterministic test split in `cfg_test_split_paths.csv` so that later experiments would use the same test examples. With `cfg_explanation_comparison.py`, I compared gradient-based edge explanations for the original CFGs and the perturbed ones. At 20% edge removal, about 3.69% of predictions flipped, but overlap between the top 20 explained edges dropped to about 63.92%. At 50% removal, the overlap was about 45.24%, while about 12.14% of predictions flipped. This made me interested in whether explanation changes might show a warning signal before the prediction changes.
6. **Running more perturbation repeats.** I then used `perturbation_split.py` to test edge removal from 1% to 90%, with five random repeats at each level. More aggressive removal caused more prediction changes, but also broke the CFGs into many disconnected pieces. At 90% removal, around 31.77% of predictions flipped, while the largest connected component averaged only about 6.5% of the graph’s nodes. Malware-to-benign flips were still uncommon.
7. **Focusing on malware-to-benign flips.** I wrote `perturbation_split-extended.py` to run 20 repeats at each level and save graph data and explanation results for malicious CFGs that flipped to benign. There were 253 such variants across the run, but they came from just seven original CFGs. To compare explanations across different CFGs, I wrote `compare_feature_attributions.py`. It uses Integrated Gradients to summarize each graph into the same 69 feature dimensions, then compares the flipped variants with correctly classified benign CFGs. The flipped variants had an average Jensen–Shannon distance of about 0.50 from the benign reference profiles, compared with about 0.20 between benign profiles. That looks interesting, but the profiles barely changed from the original malicious samples, with an average distance of about 0.003. So, right now, the results suggest that the groups have different attribution profiles, but do not show that explanation *drift* is what identifies the flips.

### What I learned and what is still uncertain

- **I only have precomputed CFGs for this work.** I have not established a way to modify the original executable files and regenerate their CFGs.
- **Deleting CFG edges does not preserve program behavior.** The perturbations in my experiments are synthetic graph changes, not verified changes to working programs.
- **Explanations from different graphs need a shared representation.** Edge numbers only identify edges inside one graph, so comparing edge IDs across two different programs is not meaningful. I used fixed-width feature profiles instead, but the opcode features are hashed and can collide.
- **The number of independent flip examples is small.** Even though there are 253 flipped variants, they come from only seven original CFGs. I need to report results by original sample and avoid treating every repeat as a separate example.
- **My current results do not directly answer the main question.** The edge explanations change when I remove edges, and the flipped variants often look different from benign examples. But their feature profiles stay close to the original malicious profiles. I still need to test whether that difference can reliably help identify a flip.
- **I need a stronger evaluation setup.** The saved model checkpoint was selected using test accuracy. For future experiments, I should use a validation set for model selection, keep a separate final test set, try more than one training seed, and report uncertainty.

## What I Plan to Do in CS298

### Research question

**Can explanation summaries help identify malicious CFGs that the model classifies as benign after a controlled graph change, and do they add anything beyond model confidence and basic graph measurements?**

### Possible week-by-week plan

| Week | Planned work | Deliverable |
|---|---|---|
| 1 | Meet with my advisor, settle the scope, and check what data and computing resources I can use. | An agreed project plan and a data-access checklist. |
| 2 | Find and verify the original binaries corresponding to the available CFGs, if access and permissions allow. | A documented set of available binaries, labels, timestamps, and limitations. |
| 3 | Build a small pipeline to generate CFGs and attributed flow graphs (AFGs) from approved samples. Check that the generated graphs are consistent and usable. | A tested graph-generation pipeline and a small sample of generated CFGs and AFGs. |
| 4 | Train a new GNN using the manually generated CFGs and AFGs. Keep training, validation, and test samples separated by original program. | A new model, saved split files, and baseline metrics. |
| 5 | Reproduce the current graph-space perturbation experiment with the new model and explanation summaries. | Comparable baseline results for the new representation and model. |
| 6 | Study the method in Zapzalka et al. on semantics-preserving node injection against attributed CFGs. Work with my advisor to decide which parts can be responsibly and realistically adapted to our graph format and available binaries. | A written method comparison and a reviewed adaptation plan. |
| 7 | If approved and technically feasible, generate a small set of manually modified samples using the reviewed method. Verify executable validity and behavior with an approved test procedure, and regenerate their CFGs and AFGs. If that is not feasible, continue with carefully labelled graph-space tests. | A validated pilot set, or a documented reason to keep the study graph-level. |
| 8 | Explain original and modified graphs using shared feature profiles and graph-appropriate structural summaries. Compare successful malicious-to-benign cases with genuine benign cases. | Per-sample prediction and explanation comparison results. |
| 9 | Test whether explanation changes or profile differences flag modified samples, and compare performance with confidence, prediction margin, and structural baselines. | Initial results for the explanation-drift hypothesis. |
| 10 | Add a temporal evaluation if reliable sample dates or collection periods are available. Train on earlier samples and evaluate on later samples, then examine whether explanations change as well as predictions. | Temporal-split results and a check of whether explanation behavior shifts over time. |
| 11 | Evaluate both questions with source-grouped splits, uncertainty estimates, and false-positive and false-negative analysis. | Final comparison tables, plots, and limitations. |
| 12 | Write up the methods and findings, revise with my advisor, and prepare a presentation. | Final CS298 report and presentation. |

This plan is a starting point, and I expect it to change after I talk with my advisor. The executable-modification work depends on access to the original binaries, permission, and appropriate supervision. The AFG and CFG generation pipeline will also need to be checked against the graph definitions used by the method I plan to study. Temporal evaluation depends on having trustworthy time information. If any of these conditions are not met, I can still complete a useful study using clearly labelled graph-space perturbations and an available time-based split.

## References

1. H. Shokouhinejad, G. Higgins, R. Razavi-Far, H. Mohammadian, and A. A. Ghorbani, “On the Consistency of GNN Explanations for Malware Detection,” *Information Sciences*, vol. 721, 2025, article 122603. [https://doi.org/10.1016/j.ins.2025.122603](https://doi.org/10.1016/j.ins.2025.122603)
2. Canadian Institute for Cybersecurity, “CIC Dynamically Generated Graphs for Malware Analysis (CIC-DGG-2025),” dataset documentation. [https://www.unb.ca/cic/datasets/cic-dgg-2025.html](https://www.unb.ca/cic/datasets/cic-dgg-2025.html)
3. J. Li, M. Pang, Y. Dong, J. Jia, and B. Wang, “Graph Neural Network Explanations are Fragile,” in *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235, 2024, pp. 28551–28567. [https://proceedings.mlr.press/v235/li24bd.html](https://proceedings.mlr.press/v235/li24bd.html)
4. D. Zapzalka, S. Salem, and D. Mohaisen, “Semantics-Preserving Node Injection Attacks Against GNN-Based ACFG Malware Classifiers,” *IEEE Transactions on Dependable and Secure Computing*, vol. 22, no. 1, 2025, pp. 549–560. [https://doi.org/10.1109/TDSC.2024.3409410](https://doi.org/10.1109/TDSC.2024.3409410)
5. H. Peng et al., “Evading Control Flow Graph Based GNN Malware Detectors via Active Opcode Insertion Method with Maliciousness Preserving,” *Scientific Reports*, vol. 15, 2025, article 9174. [https://doi.org/10.1038/s41598-025-92023-7](https://doi.org/10.1038/s41598-025-92023-7)
6. M. Sundararajan, A. Taly, and Q. Yan, “Axiomatic Attribution for Deep Networks,” in *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70, 2017, pp. 3319–3328. [https://proceedings.mlr.press/v70/sundararajan17a.html](https://proceedings.mlr.press/v70/sundararajan17a.html)
7. D. Zapzalka, S. Salem, and D. Mohaisen, “Semantics-Preserving Node Injection Attacks Against GNN-Based ACFG Malware Classifiers,” IEEE Computer Society Digital Library record. [https://ieeexplore.ieee.org/document/10547349](https://ieeexplore.ieee.org/document/10547349)
8. T. Chow et al., “Drift Forensics of Malware Classifiers,” in *Proceedings of the 2023 ACM Workshop on Artificial Intelligence and Security*, 2023. [https://fabio.pierazzi.com/assets/pdf/aisec23-drift-forensics.pdf](https://fabio.pierazzi.com/assets/pdf/aisec23-drift-forensics.pdf)
