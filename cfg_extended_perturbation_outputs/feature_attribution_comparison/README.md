# Shared-feature attribution comparison

- Correctly classified benign references: 119
- Saved malicious-to-benign variants analyzed: 253
- Unique source malicious CFGs among those variants: 7
- Integrated Gradients steps: 32
- Shared profile width: 69 dimensions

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
