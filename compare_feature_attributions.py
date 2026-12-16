from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool
from tqdm.auto import tqdm


# Compare fixed-width node-feature attribution profiles across CFGs.
# These are graph-space experiments over precomputed CFGs; they do not
# demonstrate behavior-preserving executable modifications.
CHECKPOINT_PATH = Path("cfg_gcn_requested_all_usable_1261_epochs_100_best.pt")
TEST_SPLIT_PATH = Path("cfg_test_split_paths.csv")
OUTPUT_DIR = Path("cfg_extended_perturbation_outputs")
VARIANTS_DIR = OUTPUT_DIR / "flipped_variants"
PLOTS_DIR = OUTPUT_DIR / "feature_attribution_comparison"

OPCODE_FEATURES = 64
STRUCTURAL_FEATURES = [
    "log_block_size",
    "log_instruction_count",
    "log_in_degree",
    "log_out_degree",
    "is_simprocedure",
]
FEATURE_NAMES = [
    *[f"opcode_hash_{index:02d}" for index in range(OPCODE_FEATURES)],
    *STRUCTURAL_FEATURES,
]
IG_STEPS = 32
TOP_FEATURES = 15
SEED = 42

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


class CFGGCN(nn.Module):
    def __init__(
        self,
        input_features: int = OPCODE_FEATURES + len(STRUCTURAL_FEATURES),
        hidden_features: int = 64,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.conv1 = GCNConv(input_features, hidden_features)
        self.conv2 = GCNConv(hidden_features, hidden_features)
        self.conv3 = GCNConv(hidden_features, hidden_features)
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(hidden_features, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index).relu()
        x = self.dropout(x)
        x = self.conv2(x, edge_index).relu()
        x = self.dropout(x)
        x = self.conv3(x, edge_index).relu()
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        return self.classifier(global_mean_pool(x, batch))


if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH.resolve()}")
if not TEST_SPLIT_PATH.exists():
    raise FileNotFoundError(f"Test split not found: {TEST_SPLIT_PATH.resolve()}")
if not VARIANTS_DIR.exists():
    raise FileNotFoundError(f"Saved variants not found: {VARIANTS_DIR.resolve()}")

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model = CFGGCN(
    input_features=int(checkpoint.get("input_features", len(FEATURE_NAMES))),
    hidden_features=int(checkpoint.get("hidden_features", 64)),
    num_classes=int(checkpoint.get("num_classes", 2)),
).to(device)
state_dict = checkpoint.get("model_state_dict", checkpoint)
state_dict = {
    key.removeprefix("module."): value
    for key, value in state_dict.items()
}
model.load_state_dict(state_dict)
model.eval()

split_df = pd.read_csv(TEST_SPLIT_PATH)
if "split" in split_df.columns:
    split_df = split_df[split_df["split"].eq("test")]
split_df = split_df.sort_values("test_index")
row_by_index = {
    int(row.test_index): row
    for row in split_df.itertuples(index=False)
}

flip_csv = OUTPUT_DIR / "malware_to_benign_flips.csv"
if not flip_csv.exists():
    raise FileNotFoundError(f"Flip results not found: {flip_csv.resolve()}")
flip_df = pd.read_csv(flip_csv)
if flip_df.empty:
    raise RuntimeError("The flip CSV contains no successful malicious-to-benign variants.")


class FixedGraphExplanationModel(nn.Module):
    """Captum wrapper: vary node features while keeping the graph topology fixed."""

    def __init__(self, base_model: CFGGCN, edge_index: torch.Tensor) -> None:
        super().__init__()
        self.base_model = base_model
        self.register_buffer("edge_index", edge_index)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model(x, self.edge_index)


def integrated_gradients_profile(
    graph: Data,
    target_class: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return signed and absolute per-feature attributions aggregated over nodes."""
    graph = graph.to(device)
    wrapper = FixedGraphExplanationModel(model, graph.edge_index).to(device)
    explainer = IntegratedGradients(wrapper)
    baseline = torch.zeros_like(graph.x)
    attribution = explainer.attribute(
        graph.x,
        baselines=baseline,
        target=target_class,
        n_steps=IG_STEPS,
    )
    signed = attribution.sum(dim=0).detach().cpu().numpy()
    absolute = attribution.abs().sum(dim=0).detach().cpu().numpy()
    return signed, absolute


def load_clean_cfg(test_index: int) -> Data:
    row = row_by_index[test_index]
    absolute = Path(str(getattr(row, "absolute_path", "")))
    relative = Path(str(getattr(row, "path", "")))
    path = absolute if absolute.exists() else relative
    if not path.exists():
        raise FileNotFoundError(f"CFG missing for test_index={test_index}: {path}")

    # Import angr before unpickling so its serialized classes are registered.
    import angr  # noqa: F401

    with path.open("rb") as file:
        cfg = __import__("pickle").load(file)
    graph = cfg.graph
    nodes = list(graph.nodes)[:2_000]
    node_to_index = {node: index for index, node in enumerate(nodes)}

    features = []
    for node in nodes:
        row_features = [0.0] * OPCODE_FEATURES
        block = getattr(node, "block", None)
        if block is not None:
            capstone = getattr(block, "capstone", None)
            for instruction in (getattr(capstone, "insns", []) or []):
                # Feature names are deliberately hash-bin indices: collisions
                # mean they must not be interpreted as exact opcode labels.
                import hashlib

                digest = hashlib.sha1(
                    instruction.mnemonic.lower().encode("utf-8")
                ).digest()
                bin_index = (
                    int.from_bytes(digest[:4], byteorder="little")
                    % OPCODE_FEATURES
                )
                row_features[bin_index] += 1.0
        instruction_addrs = getattr(node, "instruction_addrs", None)
        row_features.extend([
            math.log1p(getattr(node, "size", None) or 0),
            math.log1p(len(instruction_addrs or [])),
            math.log1p(graph.in_degree(node)),
            math.log1p(graph.out_degree(node)),
            float(bool(getattr(node, "is_simprocedure", False))),
        ])
        features.append(row_features)

    edges = [
        [node_to_index[source], node_to_index[target]]
        for source, target in graph.edges
        if source in node_to_index and target in node_to_index
    ]
    if not edges:
        raise ValueError(f"CFG has no retained edges: {path}")
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_index = torch.cat([edge_index, edge_index[[1, 0]]], dim=1)
    return Data(
        x=torch.tensor(features, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor([int(row.label)], dtype=torch.long),
        path=str(path),
    )


def normalize_profile(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    total = np.abs(values).sum()
    if total <= 1e-12:
        return np.zeros_like(values)
    return values / total


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator <= 1e-12:
        return float("nan")
    return float(np.dot(left, right) / denominator)


def jensen_shannon_distance(left: np.ndarray, right: np.ndarray) -> float:
    """Jensen-Shannon distance in [0, 1] for normalized nonnegative profiles."""
    p = np.clip(np.asarray(left, dtype=float), 0.0, None)
    q = np.clip(np.asarray(right, dtype=float), 0.0, None)
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    midpoint = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    divergence = 0.5 * kl(p, midpoint) + 0.5 * kl(q, midpoint)
    return float(np.sqrt(max(0.0, divergence)))


def profile_row(
    *,
    sample_id: str,
    role: str,
    test_index: int,
    path: str,
    target_class: int,
    signed_profile: np.ndarray,
    absolute_profile: np.ndarray,
    fraction: float | None = None,
    repeat: int | None = None,
) -> dict:
    normalized_signed = normalize_profile(signed_profile)
    normalized_absolute = normalize_profile(absolute_profile)
    return {
        "sample_id": sample_id,
        "role": role,
        "test_index": test_index,
        "path": path,
        "target_class": target_class,
        "fraction": fraction,
        "repeat": repeat,
        "signed_profile_json": json.dumps(normalized_signed.tolist()),
        "absolute_profile_json": json.dumps(normalized_absolute.tolist()),
        **{
            f"abs_attr_{name}": float(value)
            for name, value in zip(FEATURE_NAMES, normalized_absolute)
        },
        **{
            f"signed_attr_{name}": float(value)
            for name, value in zip(FEATURE_NAMES, normalized_signed)
        },
    }


profile_records: list[dict] = []
profile_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, str]] = {}


def get_clean_profile(test_index: int, target_class: int):
    key = (test_index, target_class)
    if key not in profile_cache:
        graph = load_clean_cfg(test_index)
        signed, absolute = integrated_gradients_profile(graph, target_class)
        profile_cache[key] = (signed, absolute, graph.path)
    return profile_cache[key]


# Explain correctly classified benign CFGs, using the benign output.
benign_reference_ids = sorted({
    int(index)
    for index in pd.read_csv(OUTPUT_DIR / "benign_reference_samples.csv")["test_index"]
})
benign_profiles: list[np.ndarray] = []

for test_index in tqdm(benign_reference_ids, desc="Explaining benign references"):
    signed, absolute, path = get_clean_profile(test_index, target_class=0)
    profile = normalize_profile(absolute)
    benign_profiles.append(profile)
    profile_records.append(profile_row(
        sample_id=f"benign_{test_index}",
        role="correct_benign_reference",
        test_index=test_index,
        path=path,
        target_class=0,
        signed_profile=signed,
        absolute_profile=absolute,
    ))

if not benign_profiles:
    raise RuntimeError("No benign reference profiles were available.")

benign_profiles_np = np.stack(benign_profiles)
benign_centroid = benign_profiles_np.mean(axis=0)
benign_centroid = normalize_profile(benign_centroid)


def compare_to_benign(profile: np.ndarray) -> dict:
    similarities = np.array([cosine(profile, reference) for reference in benign_profiles_np])
    distances = np.array([
        jensen_shannon_distance(profile, reference)
        for reference in benign_profiles_np
    ])
    return {
        "cosine_to_benign_centroid": cosine(profile, benign_centroid),
        "mean_cosine_to_benign_references": float(np.nanmean(similarities)),
        "max_cosine_to_benign_references": float(np.nanmax(similarities)),
        "mean_js_distance_to_benign_references": float(np.nanmean(distances)),
        "min_js_distance_to_benign_references": float(np.nanmin(distances)),
    }


# Profile each saved flipped variant explaining its benign-class output.
variant_rows = []
variant_profiles_by_id: dict[str, np.ndarray] = {}
variant_paths = sorted(VARIANTS_DIR.glob("*.pt"))
if not variant_paths:
    raise RuntimeError(f"No saved flipped variants found under {VARIANTS_DIR}")

for variant_path in tqdm(variant_paths, desc="Explaining flipped variants"):
    payload = torch.load(variant_path, map_location="cpu", weights_only=False)
    graph = Data(
        x=payload["x"].float(),
        edge_index=payload["edge_index"].long(),
        y=payload["y"].long(),
        path=payload["path"],
    )
    test_index = int(payload["test_index"])
    fraction = float(payload["fraction"])
    repeat = int(payload["repeat"])

    signed, absolute = integrated_gradients_profile(graph, target_class=0)
    variant_profile = normalize_profile(absolute)
    variant_profiles_by_id[variant_path.stem] = variant_profile
    original_signed, original_absolute, original_path = get_clean_profile(
        test_index,
        target_class=1,
    )
    original_profile = normalize_profile(original_absolute)
    metrics = compare_to_benign(variant_profile)

    row = {
        "variant_id": variant_path.stem,
        "variant_path": str(variant_path),
        "test_index": test_index,
        "original_path": original_path,
        "fraction": fraction,
        "repeat": repeat,
        "true_label": 1,
        "clean_prediction": int(payload["clean_prediction"]),
        "perturbed_prediction": int(payload["perturbed_prediction"]),
        "drift_from_original_malicious_profile_js": jensen_shannon_distance(
            variant_profile,
            original_profile,
        ),
        "cosine_to_original_malicious_profile": cosine(
            variant_profile,
            original_profile,
        ),
        **metrics,
    }
    variant_rows.append(row)

    profile_records.append(profile_row(
        sample_id=variant_path.stem,
        role="flipped_malicious_variant",
        test_index=test_index,
        path=original_path,
        target_class=0,
        signed_profile=signed,
        absolute_profile=absolute,
        fraction=fraction,
        repeat=repeat,
    ))


profiles_df = pd.DataFrame(profile_records)
profiles_path = PLOTS_DIR / "feature_attribution_profiles.csv"
profiles_df.to_csv(profiles_path, index=False)
comparisons_df = pd.DataFrame(variant_rows)
comparisons_path = PLOTS_DIR / "flipped_variant_benignness_comparison.csv"
comparisons_df.to_csv(comparisons_path, index=False)


# Variant-level summary, with an explicit unique-source count per level.
summary_df = (
    comparisons_df.groupby("fraction", as_index=False)
    .agg(
        variants=("variant_id", "size"),
        unique_source_cfgs=("test_index", "nunique"),
        mean_js_to_benign=("mean_js_distance_to_benign_references", "mean"),
        median_js_to_benign=("mean_js_distance_to_benign_references", "median"),
        mean_cosine_to_benign_centroid=("cosine_to_benign_centroid", "mean"),
        mean_js_drift_from_original=("drift_from_original_malicious_profile_js", "mean"),
        mean_cosine_to_original=("cosine_to_original_malicious_profile", "mean"),
    )
)
summary_path = PLOTS_DIR / "feature_attribution_summary.csv"
summary_df.to_csv(summary_path, index=False)


def save_plot(fig, name: str) -> None:
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {path}")


# Plot A: class reference distributions versus flipped variants.
benign_centroid_plot = normalize_profile(benign_centroid)
flipped_profile_matrix = np.stack(list(variant_profiles_by_id.values()))
flipped_mean = normalize_profile(flipped_profile_matrix.mean(axis=0))

feature_labels = [
    f"op{index:02d}" if index < OPCODE_FEATURES
    else STRUCTURAL_FEATURES[index - OPCODE_FEATURES].replace("_", "\n")
    for index in range(len(FEATURE_NAMES))
]
top_indices = np.argsort(flipped_mean)[-TOP_FEATURES:]
fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(top_indices))
width = 0.38
ax.bar(
    x - width / 2,
    benign_centroid_plot[top_indices],
    width,
    label="Correct benign reference mean",
)
ax.bar(
    x + width / 2,
    flipped_mean[top_indices],
    width,
    label="Flipped malicious variants mean",
)
ax.set_xticks(x)
ax.set_xticklabels([feature_labels[index] for index in top_indices], rotation=30, ha="right")
ax.set_ylabel("Normalized absolute attribution")
ax.set_title("Shared feature-attribution profile: benign references vs flipped variants")
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
save_plot(fig, "01_shared_feature_profile.png")

# Plot B: distance to correctly classified benign reference profiles.
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(
    [
        jensen_shannon_distance(
            benign_profiles_np[left],
            benign_profiles_np[right],
        )
        for left in range(len(benign_profiles_np))
        for right in range(left + 1, len(benign_profiles_np))
    ],
    bins=25,
    alpha=0.55,
    density=True,
    label="Benign-to-benign (reference scale)",
)
ax.hist(
    comparisons_df["mean_js_distance_to_benign_references"],
    bins=25,
    alpha=0.65,
    density=True,
    label="Flipped variant to benign references",
)
ax.set_xlabel("Mean Jensen–Shannon distance between normalized attribution profiles")
ax.set_ylabel("Density")
ax.set_title("Are flipped-variant profiles outside benign reference variation?")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
save_plot(fig, "02_benign_reference_distance.png")

# Plot C: how benign-profile distance changes with edge removal.
fig, ax = plt.subplots(figsize=(9, 5))
grouped = comparisons_df.groupby("fraction")[
    "mean_js_distance_to_benign_references"
]
means = grouped.mean()
errors = grouped.sem().fillna(0)
ax.errorbar(
    means.index * 100,
    means.values,
    yerr=errors.values,
    marker="o",
    capsize=4,
    label="Mean ± SE across variants",
)
ax.set_xlabel("Randomly removed CFG edge pairs (%)")
ax.set_ylabel("Mean Jensen–Shannon distance to benign references")
ax.set_title("Shared-feature attribution distance for flipped variants")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
save_plot(fig, "03_distance_vs_perturbation.png")

# Export a small text summary with interpretation caveats.
unique_sources = comparisons_df["test_index"].nunique()
summary_text = f"""# Shared-feature attribution comparison

- Correctly classified benign references: {len(benign_profiles_np)}
- Saved malicious-to-benign variants analyzed: {len(comparisons_df)}
- Unique source malicious CFGs among those variants: {unique_sources}
- Integrated Gradients steps: {IG_STEPS}
- Shared profile width: {len(FEATURE_NAMES)} dimensions

Each profile aggregates absolute Integrated Gradients over all nodes into the
same 69 input-feature dimensions (64 hashed opcode-count bins and five
structural features), then normalizes the profile. Unlike edge-index similarity,
these dimensions are shared between graphs. The opcode dimensions are hashed
and may contain collisions; they are not exact opcode identities.

The benign reference distance is an exploratory class-profile comparison.
Variants of the same original CFG are correlated, and a high/low distance alone
does not establish an evasion detector. Results come from random graph-edge
deletion in precomputed CFGs, not validated executable modifications.

See `feature_attribution_summary.csv` and
`flipped_variant_benignness_comparison.csv` for numeric results.
"""
(PLOTS_DIR / "README.md").write_text(summary_text, encoding="utf-8")

print(f"Saved profiles: {profiles_path}")
print(f"Saved variant comparisons: {comparisons_path}")
print(f"Saved summary: {summary_path}")
print("\nSummary:")
print(summary_df.to_string(index=False))
