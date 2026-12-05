"""Per-species recall chart for DeepBeak (clean test audio).

Reads the two recall files saved by the notebook and draws one chart that
compares SmallCNN and ResNet18 for each of the 30 species.

Run from the repository root:
    python plot_per_species_recall.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path("outputs/deepbeak")

# 1. Load the recall saved for each model and put them side by side.
cnn = pd.read_csv(RESULTS / "smallcnn_per_species_recall.csv")
resnet = pd.read_csv(RESULTS / "resnet18_per_species_recall.csv")
table = cnn.merge(resnet, on=["species", "genus"], suffixes=("_cnn", "_resnet"))

# 2. Sort so the species ResNet18 finds hardest are at the bottom.
table = table.sort_values(["recall_resnet", "recall_cnn"]).reset_index(drop=True)

# 3. One row per species: a grey line joins the two models' recall.
fig, ax = plt.subplots(figsize=(7, 7.5))
ax.hlines(table.index, table["recall_cnn"], table["recall_resnet"],
          color="#c8c8c8", linewidth=2, zorder=1)
# Squares for SmallCNN and circles for ResNet18, so a tie still shows both.
ax.scatter(table["recall_cnn"], table.index, s=70, marker="s", color="#f47230",
           edgecolor="white", linewidth=1, label="SmallCNN (baseline)", zorder=2)
ax.scatter(table["recall_resnet"], table.index, s=38, marker="o", color="#257de0",
           edgecolor="white", linewidth=1, label="ResNet18 (pretrained)", zorder=3)

# 4. Labels and layout.
ax.set_yticks(table.index)
ax.set_yticklabels(table["species"] + "  (" + table["genus"] + ")", fontsize=8)
ax.set_xlim(-0.03, 1.03)
ax.set_xlabel("Recall on clean test audio")
ax.set_title("Per-species recall: SmallCNN vs ResNet18", loc="left", fontsize=12)
ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()

out = RESULTS / "per_species_recall.png"
fig.savefig(out, dpi=200)
print("Saved", out)
