from __future__ import annotations

import hashlib
import json
import math
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool
from tqdm.auto import tqdm


# This is a graph-space stress test, not a PE mutation or evasion generator.
CHECKPOINT_PATH = Path("cfg_gcn_requested_all_usable_1261_epochs_100_best.pt")
TEST_SPLIT_PATH = Path("cfg_test_split_paths.csv")
OUTPUT_DIR = Path("cfg_extended_perturbation_outputs")
PLOTS_DIR = OUTPUT_DIR / "plots"
VARIANTS_DIR = OUTPUT_DIR / "flipped_variants"

MAX_NODES = 2_000
OPCODE_FEATURES = 64
HIDDEN_FEATURES = 64
SEED = 42

# Independent random graph perturbations per test CFG and removal level.
PERTURBATION_FRACTIONS = [
    0.01, 0.05, 0.10, 0.20, 0.30, 0.40,
    0.50, 0.60, 0.70, 0.80, 0.90,
]
PERTURBATION_REPEATS = 20
TOP_K = 20

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
VARIANTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print(
    "NOTE: random edge removal changes CFG objects only; it does not modify "
    "executables or establish semantic equivalence."
)


def opcode_index(mnemonic: str) -> int:
    digest = hashlib.sha1(mnemonic.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little") % OPCODE_FEATURES


def node_features(node, graph) -> list[float]:
    features = [0.0] * OPCODE_FEATURES
    block = getattr(node, "block", None)

    if block is not None:
        capstone = getattr(block, "capstone", None)
        instructions = getattr(capstone, "insns", []) or []
        for instruction in instructions:
            features[opcode_index(instruction.mnemonic.lower())] += 1.0

    instruction_addrs = getattr(node, "instruction_addrs", None)
    instruction_count = len(instruction_addrs or [])
    block_size = getattr(node, "size", None) or 0
    in_degree = graph.in_degree(node)
    out_degree = graph.out_degree(node)

    features.extend([
        math.log1p(block_size),
        math.log1p(instruction_count),
        math.log1p(in_degree),
        math.log1p(out_degree),
        float(bool(getattr(node, "is_simprocedure", False))),
    ])
    return features


def load_cfg(path: Path, label: int) -> Data | None:
    with path.open("rb") as file:
        cfg = pickle.load(file)

    graph = cfg.graph
    nodes = list(graph.nodes)
    if len(nodes) < 2:
        return None

    nodes = nodes[:MAX_NODES]
    node_to_index = {node: index for index, node in enumerate(nodes)}
    features = [node_features(node, graph) for node in nodes]

    edges = [
        [node_to_index[source], node_to_index[target]]
        for source, target in graph.edges
        if source in node_to_index and target in node_to_index
    ]
    if not edges:
        return None

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_index = torch.cat([edge_index, edge_index[[1, 0]]], dim=1)

    return Data(
        x=torch.tensor(features, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor([label], dtype=torch.long),
        path=str(path),
    )


class CFGGCN(nn.Module):
    def __init__(
        self,
        input_features: int,
        hidden_features: int = HIDDEN_FEATURES,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.conv1 = GCNConv(input_features, hidden_features)
        self.conv2 = GCNConv(hidden_features, hidden_features)
        self.conv3 = GCNConv(hidden_features, hidden_features)
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(hidden_features, num_classes)

    def forward(self, data: Data) -> torch.Tensor:
        x = self.conv1(data.x, data.edge_index).relu()
        x = self.dropout(x)
        x = self.conv2(x, data.edge_index).relu()
        x = self.dropout(x)
        x = self.conv3(x, data.edge_index).relu()
        graph_embedding = global_mean_pool(x, data.batch)
        return self.classifier(graph_embedding)


def single_graph_batch(data: Data) -> Data:
    batch = data.clone()
    batch.batch = torch.zeros(batch.num_nodes, dtype=torch.long)
    return batch.to(device)


if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH.resolve()}")
if not TEST_SPLIT_PATH.exists():
    raise FileNotFoundError(f"Test split not found: {TEST_SPLIT_PATH.resolve()}")

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
state_dict = checkpoint.get("model_state_dict", checkpoint)
if not isinstance(state_dict, dict):
    raise TypeError("Checkpoint does not contain a PyTorch state_dict.")
state_dict = {
    key.removeprefix("module."): value
    for key, value in state_dict.items()
}

model = CFGGCN(OPCODE_FEATURES + 5).to(device)
model.load_state_dict(state_dict)
model.eval()
for parameter in model.parameters():
    parameter.requires_grad = False

print(f"Loaded frozen checkpoint: {CHECKPOINT_PATH}")


split_df = pd.read_csv(TEST_SPLIT_PATH)
if "split" in split_df.columns:
    split_df = split_df[split_df["split"].eq("test")].copy()
split_df = split_df.sort_values("test_index").reset_index(drop=True)

test_dataset: list[tuple[int, Data]] = []
skipped: list[tuple[str, str]] = []

for row in tqdm(
    split_df.itertuples(index=False),
    total=len(split_df),
    desc="Loading test CFGs",
):
    raw_path = getattr(row, "absolute_path", None) or getattr(row, "path")
    path = Path(raw_path)
    if not path.exists():
        relative_path = Path(getattr(row, "path"))
        if relative_path.exists():
            path = relative_path
    try:
        data = load_cfg(path, int(row.label))
        if data is None:
            skipped.append((str(path), "unusable CFG"))
        else:
            test_dataset.append((int(row.test_index), data))
    except Exception as exc:
        skipped.append((str(path), f"{type(exc).__name__}: {exc}"))

if skipped:
    print(f"Warning: skipped {len(skipped)} CFGs while loading.")
if not test_dataset:
    raise RuntimeError("No test CFGs could be loaded.")
print(f"Loaded test CFGs: {len(test_dataset)}")


@torch.no_grad()
def predict_one(data: Data) -> dict[str, float | int]:
    logits = model(single_graph_batch(data))
    probabilities = logits.softmax(dim=1)[0]
    return {
        "prediction": int(probabilities.argmax().item()),
        "probability_benign": float(probabilities[0].item()),
        "probability_malicious": float(probabilities[1].item()),
        "confidence": float(probabilities.max().item()),
    }


def unique_undirected_edges(edge_index: torch.Tensor) -> list[tuple[int, int]]:
    return sorted({
        (min(source, target), max(source, target))
        for source, target in edge_index.t().tolist()
        if source != target
    })


def remove_random_edge_pairs(data: Data, fraction: float, seed: int) -> Data:
    perturbed = data.clone()
    pairs = unique_undirected_edges(perturbed.edge_index)
    if not pairs:
        return perturbed

    remove_count = int(len(pairs) * fraction)
    remove_count = min(remove_count, len(pairs) - 1)
    generator = torch.Generator().manual_seed(seed)
    selected = set(
        torch.randperm(len(pairs), generator=generator)[:remove_count].tolist()
    )
    removed_pairs = {pairs[index] for index in selected}

    keep_mask = torch.tensor(
        [
            (min(source, target), max(source, target)) not in removed_pairs
            for source, target in perturbed.edge_index.t().tolist()
        ],
        dtype=torch.bool,
        device=perturbed.edge_index.device,
    )
    perturbed.edge_index = perturbed.edge_index[:, keep_mask]
    return perturbed


def structural_stats(data: Data) -> dict[str, float | int]:
    num_nodes = data.num_nodes
    parent = list(range(num_nodes))
    sizes = [1] * num_nodes

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for source, target in unique_undirected_edges(data.edge_index):
        left, right = find(source), find(target)
        if left != right:
            if sizes[left] < sizes[right]:
                left, right = right, left
            parent[right] = left
            sizes[left] += sizes[right]

    components: dict[int, int] = {}
    for node in range(num_nodes):
        root = find(node)
        components[root] = components.get(root, 0) + 1

    return {
        "num_nodes": num_nodes,
        "num_edge_pairs": len(unique_undirected_edges(data.edge_index)),
        "num_components": len(components),
        "largest_component_fraction": (
            max(components.values(), default=0) / max(1, num_nodes)
        ),
    }


def edge_explanation(data: Data, target_class: int) -> tuple[dict, float]:
    """Gradient saliency over edge weights; reverse edges are combined."""
    batch = single_graph_batch(data)
    edge_weight = torch.ones(
        data.edge_index.size(1),
        dtype=data.x.dtype,
        device=device,
        requires_grad=True,
    )

    model.zero_grad(set_to_none=True)
    logits = edge_weight_forward(batch, edge_weight)
    target_logit = logits[0, target_class]
    target_logit.backward()
    if edge_weight.grad is None:
        raise RuntimeError("Could not compute gradients for edge weights.")

    directed_scores = (
        edge_weight.grad.detach().abs() * edge_weight.detach().abs()
    ).cpu().tolist()
    pair_scores: dict[tuple[int, int], float] = {}
    edge_list = data.edge_index.t().detach().cpu().tolist()
    for index, (source, target) in enumerate(edge_list):
        pair = (min(source, target), max(source, target))
        pair_scores[pair] = pair_scores.get(pair, 0.0) + directed_scores[index]

    total = sum(pair_scores.values())
    if total > 0:
        pair_scores = {pair: score / total for pair, score in pair_scores.items()}
    return pair_scores, float(target_logit.detach().cpu().item())


def edge_weight_forward(batch: Data, edge_weight: torch.Tensor) -> torch.Tensor:
    x = model.conv1(batch.x, batch.edge_index, edge_weight=edge_weight).relu()
    x = model.conv2(x, batch.edge_index, edge_weight=edge_weight).relu()
    x = model.conv3(x, batch.edge_index, edge_weight=edge_weight).relu()
    pooled = global_mean_pool(x, batch.batch)
    return model.classifier(pooled)


def top_edges(scores: dict, k: int = TOP_K) -> list[dict]:
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
    return [
        {"source": pair[0], "target": pair[1], "score": float(score)}
        for pair, score in ranked
    ]


def cosine_similarity(left: dict, right: dict) -> float:
    keys = set(left) | set(right)
    if not keys:
        return float("nan")
    left_vector = np.array([left.get(key, 0.0) for key in keys])
    right_vector = np.array([right.get(key, 0.0) for key in keys])
    denominator = np.linalg.norm(left_vector) * np.linalg.norm(right_vector)
    if denominator == 0:
        return float("nan")
    return float(np.dot(left_vector, right_vector) / denominator)


def explanation_metrics(clean_scores: dict, variant_scores: dict) -> dict:
    clean_top = {pair for pair, _ in sorted(
        clean_scores.items(), key=lambda item: item[1], reverse=True
    )[:TOP_K]}
    variant_top = {pair for pair, _ in sorted(
        variant_scores.items(), key=lambda item: item[1], reverse=True
    )[:TOP_K]}
    union = set(clean_scores) | set(variant_scores)
    clean_vector = np.array([clean_scores.get(pair, 0.0) for pair in union])
    variant_vector = np.array([variant_scores.get(pair, 0.0) for pair in union])
    distance = float(0.5 * np.abs(clean_vector - variant_vector).sum())
    return {
        "attribution_l1_distance_from_malicious_clean": distance,
        "top_k_overlap_with_malicious_clean": (
            len(clean_top & variant_top) / max(1, min(len(clean_top), len(variant_top)))
        ),
        "cosine_similarity_with_malicious_clean": cosine_similarity(
            clean_scores, variant_scores
        ),
        "clean_top_k_removed_fraction": (
            len(clean_top - set(variant_scores)) / max(1, len(clean_top))
        ),
        "clean_top_edges_json": json.dumps(top_edges(clean_scores)),
        "variant_top_edges_json": json.dumps(top_edges(variant_scores)),
    }


# Cache clean predictions and explanations. Only malicious samples initially
# classified as malicious are used for the target-flip cohort.
clean_by_index: dict[int, dict] = {}
malicious_clean_explanations: dict[int, dict] = {}
benign_reference_explanations: list[dict] = []
clean_records = []

for test_index, graph in tqdm(test_dataset, desc="Clean predictions/explanations"):
    prediction = predict_one(graph)
    label = int(graph.y.item())
    record = {
        "test_index": test_index,
        "path": graph.path,
        "true_label": label,
        **prediction,
    }
    clean_by_index[test_index] = {"graph": graph, **record}
    clean_records.append(record)

    # Reference class is genuine benign CFGs correctly classified as benign.
    if label == 0 and prediction["prediction"] == 0:
        scores, _ = edge_explanation(graph, target_class=0)
        benign_reference_explanations.append({
            "test_index": test_index,
            "scores": scores,
        })

    if label == 1 and prediction["prediction"] == 1:
        scores, _ = edge_explanation(graph, target_class=1)
        malicious_clean_explanations[test_index] = scores

pd.DataFrame(clean_records).to_csv(
    OUTPUT_DIR / "clean_test_predictions.csv", index=False
)
if not benign_reference_explanations:
    raise RuntimeError("No correctly classified benign CFGs for reference.")
print(f"Correctly classified benign references: {len(benign_reference_explanations)}")
print(f"Initially detected malicious CFGs: {len(malicious_clean_explanations)}")


records = []
flipped_variants: list[tuple[dict, Data]] = []
total_runs = len(test_dataset) * len(PERTURBATION_FRACTIONS) * PERTURBATION_REPEATS
progress = tqdm(total=total_runs, desc="Random CFG edge-removal variants")

for fraction in PERTURBATION_FRACTIONS:
    for repeat in range(PERTURBATION_REPEATS):
        for test_index, clean_graph in test_dataset:
            clean = clean_by_index[test_index]
            variant = remove_random_edge_pairs(
                clean_graph,
                fraction=fraction,
                seed=SEED + repeat * 1_000_003 + test_index * 97,
            )
            result = predict_one(variant)
            structure = structural_stats(variant)
            label = int(clean_graph.y.item())
            was_correctly_detected_malware = (
                label == 1 and clean["prediction"] == 1
            )
            flips_to_benign = (
                was_correctly_detected_malware and result["prediction"] == 0
            )

            row = {
                "test_index": test_index,
                "path": clean_graph.path,
                "true_label": label,
                "fraction": fraction,
                "repeat": repeat,
                "clean_prediction": clean["prediction"],
                "perturbed_prediction": result["prediction"],
                "clean_probability_malicious": clean["probability_malicious"],
                "perturbed_probability_malicious": result["probability_malicious"],
                "clean_confidence": clean["confidence"],
                "perturbed_confidence": result["confidence"],
                "prediction_flipped": (
                    clean["prediction"] != result["prediction"]
                ),
                "malware_to_benign": flips_to_benign,
                **structure,
            }
            row["edge_retention_fraction"] = (
                structure["num_edge_pairs"]
                / max(
                    1,
                    len(unique_undirected_edges(clean_graph.edge_index)),
                )
            )

            if flips_to_benign:
                # Explain the perturbed graph's benign prediction. Compare it
                # with benign references and its original malicious explanation.
                benign_scores, target_logit = edge_explanation(variant, 0)
                clean_scores = malicious_clean_explanations[test_index]
                row.update(explanation_metrics(clean_scores, benign_scores))
                row["perturbed_benign_target_logit"] = target_logit

                ref_similarities = [
                    cosine_similarity(benign_scores, reference["scores"])
                    for reference in benign_reference_explanations
                ]
                row["mean_cosine_similarity_to_benign_reference"] = float(
                    np.nanmean(ref_similarities)
                )
                row["max_cosine_similarity_to_benign_reference"] = float(
                    np.nanmax(ref_similarities)
                )
                row["mean_attribution_distance_to_benign_reference"] = float(
                    np.nanmean([
                        0.5 * sum(
                            abs(
                                benign_scores.get(pair, 0.0)
                                - reference["scores"].get(pair, 0.0)
                            )
                            for pair in set(benign_scores) | set(reference["scores"])
                        )
                        for reference in benign_reference_explanations
                    ])
                )
                row["benign_target_top_edges_json"] = json.dumps(
                    top_edges(benign_scores)
                )

                # Persist only the graph representation of the flipped variant
                # and the associated data; no PE executable is written.
                variant_id = (
                    f"test{test_index:04d}_"
                    f"remove{int(fraction * 100):02d}_"
                    f"repeat{repeat:03d}"
                )
                graph_path = VARIANTS_DIR / f"{variant_id}.pt"
                torch.save({
                    "x": variant.x.cpu(),
                    "edge_index": variant.edge_index.cpu(),
                    "y": variant.y.cpu(),
                    "path": variant.path,
                    "test_index": test_index,
                    "fraction": fraction,
                    "repeat": repeat,
                    "clean_prediction": clean["prediction"],
                    "perturbed_prediction": result["prediction"],
                }, graph_path)
                row["saved_variant_path"] = str(graph_path)
                flipped_variants.append((row.copy(), variant))

            records.append(row)
            progress.update(1)

progress.close()

results_df = pd.DataFrame(records)
results_path = OUTPUT_DIR / "extended_perturbation_results.csv"
results_df.to_csv(results_path, index=False)
print(f"Saved variant-level results: {results_path}")
print(f"Successful malicious-to-benign flips: {int(results_df['malware_to_benign'].sum())}")
print(f"Unique flipped malicious CFGs: {results_df.loc[results_df['malware_to_benign'], 'test_index'].nunique()}")


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fraction, group in results.groupby("fraction", sort=True):
        eligible = group[
            (group["true_label"] == 1)
            & (group["clean_prediction"] == 1)
        ]
        flips = eligible[eligible["perturbed_prediction"] == 0]
        rows.append({
            "fraction": fraction,
            "total_variants": len(group),
            "eligible_malicious_variants": len(eligible),
            "malware_to_benign_flips": len(flips),
            "unique_flipped_malicious_cfgs": flips["test_index"].nunique(),
            "malware_to_benign_rate": (
                len(flips) / max(1, len(eligible))
            ),
            "all_graph_prediction_flip_rate": group["prediction_flipped"].mean(),
            "mean_edge_retention_fraction": group["edge_retention_fraction"].mean(),
            "mean_perturbed_components": group["num_components"].mean(),
            "mean_largest_component_fraction": (
                group["largest_component_fraction"].mean()
            ),
            "mean_explanation_drift_on_flips": (
                flips["attribution_l1_distance_from_malicious_clean"].mean()
                if len(flips) else np.nan
            ),
            "mean_benign_reference_cosine_on_flips": (
                flips["mean_cosine_similarity_to_benign_reference"].mean()
                if len(flips) else np.nan
            ),
            "mean_benign_reference_distance_on_flips": (
                flips["mean_attribution_distance_to_benign_reference"].mean()
                if len(flips) else np.nan
            ),
        })
    return pd.DataFrame(rows)


summary_df = summarize(results_df)
summary_path = OUTPUT_DIR / "extended_perturbation_summary.csv"
summary_df.to_csv(summary_path, index=False)
print("\nSummary:")
print(summary_df.to_string(index=False))
print(f"Saved summary: {summary_path}")

flips_df = results_df[results_df["malware_to_benign"]].copy()
flips_df.to_csv(OUTPUT_DIR / "malware_to_benign_flips.csv", index=False)


def save_figure(fig, filename: str) -> None:
    path = PLOTS_DIR / filename
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {path}")


# Plot 1: flip counts/rates. Counts expose the scarcity of independent CFGs.
fig, ax1 = plt.subplots(figsize=(9, 5))
x = summary_df["fraction"] * 100
ax1.plot(
    x,
    summary_df["malware_to_benign_rate"] * 100,
    marker="o",
    color="darkred",
    label="Malware → benign rate",
)
ax1.set_xlabel("Randomly removed CFG edge pairs (%)")
ax1.set_ylabel("Rate among initially detected malicious variants (%)")
ax1.set_title("Malware-to-benign flips under random CFG edge removal")
ax1.grid(alpha=0.3)
ax2 = ax1.twinx()
ax2.bar(
    x,
    summary_df["unique_flipped_malicious_cfgs"],
    width=2.2,
    alpha=0.22,
    color="steelblue",
    label="Unique flipped CFGs",
)
ax2.set_ylabel("Unique malicious CFGs with ≥1 flip")
handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left")
fig.tight_layout()
save_figure(fig, "01_malware_to_benign_flips.png")

# Plot 2: drift from the original malicious explanation for flipped variants.
if not flips_df.empty:
    fig, ax = plt.subplots(figsize=(9, 5))
    drift = flips_df.groupby("fraction")[
        "attribution_l1_distance_from_malicious_clean"
    ]
    means = drift.mean()
    errors = drift.sem().fillna(0)
    ax.errorbar(
        means.index * 100,
        means.values,
        yerr=errors.values,
        marker="o",
        capsize=4,
        label="Mean ± SE across variants",
    )
    ax.set_xlabel("Randomly removed CFG edge pairs (%)")
    ax.set_ylabel("Attribution L1 distance")
    ax.set_title("Explanation drift for malicious CFGs that flip to benign")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "02_flip_explanation_drift.png")

# Plot 3: similarity of the flipped variant's benign-target explanation to
# correctly classified genuine-benign reference explanations.
if not flips_df.empty:
    fig, ax = plt.subplots(figsize=(9, 5))
    similarity = flips_df.groupby("fraction")[
        "mean_cosine_similarity_to_benign_reference"
    ]
    ax.errorbar(
        similarity.mean().index * 100,
        similarity.mean().values,
        yerr=similarity.sem().fillna(0).values,
        marker="o",
        capsize=4,
        color="darkgreen",
        label="Mean ± SE across flipped variants",
    )
    ax.set_xlabel("Randomly removed CFG edge pairs (%)")
    ax.set_ylabel("Mean cosine similarity to benign references")
    ax.set_title("Do flipped variants' explanations resemble benign references?")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "03_similarity_to_benign_references.png")

# Plot 4: graph fragmentation in the same sweep.
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(x, summary_df["mean_perturbed_components"], marker="o")
axes[0].set_xlabel("Randomly removed CFG edge pairs (%)")
axes[0].set_ylabel("Mean connected components")
axes[0].set_title("Graph fragmentation")
axes[0].grid(alpha=0.3)
axes[1].plot(
    x,
    summary_df["mean_largest_component_fraction"] * 100,
    marker="o",
    color="darkorange",
)
axes[1].set_xlabel("Randomly removed CFG edge pairs (%)")
axes[1].set_ylabel("Largest component (% of nodes)")
axes[1].set_title("Largest connected component")
axes[1].grid(alpha=0.3)
fig.tight_layout()
save_figure(fig, "04_structural_instability.png")

# Keep a machine-readable list of the correctly classified benign reference IDs.
pd.DataFrame([
    {
        "test_index": item["test_index"],
        "path": clean_by_index[item["test_index"]]["path"],
        "true_label": 0,
        "clean_prediction": 0,
    }
    for item in benign_reference_explanations
]).to_csv(OUTPUT_DIR / "benign_reference_samples.csv", index=False)

readme = f"""# Extended random CFG perturbation results

This is a graph-space stress test using random undirected CFG-edge removal.
It does not modify executable files or establish semantic equivalence.

- Checkpoint: `{CHECKPOINT_PATH}`
- Fixed test split: `{TEST_SPLIT_PATH}`
- Perturbation repeats per CFG/rate: {PERTURBATION_REPEATS}
- Rates: {", ".join(f"{fraction:.0%}" for fraction in PERTURBATION_FRACTIONS)}
- Correctly classified benign explanation references: {len(benign_reference_explanations)}
- Initially correctly detected malicious CFGs: {len(malicious_clean_explanations)}
- Successful malicious-to-benign variant rows: {len(flips_df)}
- Unique malicious CFGs with at least one successful flip: {flips_df["test_index"].nunique() if not flips_df.empty else 0}

For each flipped variant, the script saves the graph tensors and records:
prediction scores, explanation drift from the original malicious-target
explanation, and similarities/distances to the genuine-benign reference
explanations. Variants from the same original CFG are correlated and should not
be treated as independent samples. This analysis does not show detection of
real executable modifications.
"""
(OUTPUT_DIR / "README.md").write_text(readme, encoding="utf-8")
print(f"Saved outputs under: {OUTPUT_DIR.resolve()}")
