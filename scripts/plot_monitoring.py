"""Figures for the report from reports/monitoring_<scenario>.json.

Usage: python scripts/plot_monitoring.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ["normal", "covariate_shift", "price_shock"]
LABELS = {"normal": "Normal", "covariate_shift": "Covariate shift", "price_shock": "Price shock"}
COLORS = {"normal": "#4C78A8", "covariate_shift": "#F58518", "price_shock": "#54A24B"}
PSI_WARN, PSI_ALERT = 0.1, 0.25

reports = {s: json.loads((ROOT / f"reports/monitoring_{s}.json").read_text()) for s in SCENARIOS}

# Figure 1: PSI per feature (symlog axis because the shift in income is very large)
features = [d["feature"] for d in reports["normal"]["drift"]]
x = np.arange(len(features))
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, s in enumerate(SCENARIOS):
    psi = [d["psi"] for d in reports[s]["drift"]]
    ax.bar(x + (i - 1) * 0.27, psi, 0.27, label=LABELS[s], color=COLORS[s])
ax.set_yscale("symlog", linthresh=0.1)
ax.axhline(PSI_WARN, color="grey", ls=":", lw=1)
ax.axhline(PSI_ALERT, color="red", ls="--", lw=1)
ax.text(len(features) - 0.5, PSI_ALERT * 1.1, "alert (0.25)", color="red", ha="right", fontsize=8)
ax.text(len(features) - 0.5, PSI_WARN * 1.1, "warning (0.1)", color="grey", ha="right", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(features, rotation=35, ha="right")
ax.set_ylabel("PSI (symlog scale)")
ax.set_title("Input drift per feature compared with the training data")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(ROOT / "docs/figures/monitoring_drift_psi.png", dpi=200)

# Figure 2: RMSE per scenario against the alert threshold
ref = reports["normal"]["performance"]["reference_rmse"]
fig, ax = plt.subplots(figsize=(6, 4))
rmse = [reports[s]["performance"]["rmse"] for s in SCENARIOS]
bars = ax.bar([LABELS[s] for s in SCENARIOS], rmse, color=[COLORS[s] for s in SCENARIOS])
ax.axhline(ref, color="grey", ls=":", lw=1.2, label=f"test RMSE at training ({ref:,.0f})")
ax.axhline(ref * 1.25, color="red", ls="--", lw=1.2, label=f"alert threshold ({ref * 1.25:,.0f})")
ax.set_ylim(0, max(rmse) * 1.3)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.legend(loc="upper left", frameon=False, fontsize=8)
for b, v in zip(bars, rmse):
    ax.text(b.get_x() + b.get_width() / 2, v / 2, f"{v:,.0f}", ha="center", color="white", fontweight="bold")
ax.set_ylabel("RMSE (USD)")
ax.set_title("Live error per scenario")
fig.tight_layout()
fig.savefig(ROOT / "docs/figures/monitoring_rmse.png", dpi=200)
print("Saved docs/figures/monitoring_drift_psi.png and monitoring_rmse.png")
