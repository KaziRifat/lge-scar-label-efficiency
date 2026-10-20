import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os, sys
T = (sys.argv[1] if len(sys.argv) > 1 else "results/tables").rstrip("/") + "/"
O = "analysis/out/"; os.makedirs(O, exist_ok=True)
BLUE, ORANGE = "#2a78d6", "#eb6834"; INK, MUTED = "#222222", "#666666"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
# S1 cohort
e = pd.read_csv(T + "eda_lge.csv")
fig, ax = plt.subplots(1, 3, figsize=(7, 2.1))
ax[0].hist(e.burden_pct, bins=np.arange(0, 80, 5), color=BLUE, edgecolor="white", linewidth=1)
ax[0].set_xlabel("scar burden (% of myocardium)"); ax[0].set_ylabel("patients")
ax[1].hist(e.scar_ml, bins=np.arange(0, 125, 10), color=BLUE, edgecolor="white", linewidth=1); ax[1].set_xlabel("scar volume (mL)")
ax[2].hist(e.myo_ml, bins=np.arange(40, 185, 10), color=BLUE, edgecolor="white", linewidth=1); ax[2].set_xlabel("myocardial volume (mL)")
for a in ax: a.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(O + "supp_cohort.pdf"); plt.close(fig)
# S2 pairing audit
p = pd.read_csv(T + "pairing_verification.csv"); b = pd.read_csv(T + "pairing_best_geometry_match.csv")
fig, ax = plt.subplots(figsize=(4.2, 3.0))
ax.add_patch(plt.Rectangle((0, 0), 5, 20, facecolor="#f1f1ef", edgecolor=MUTED, lw=0.8, ls="--", zorder=0))
ax.text(5.5, 3, "same-exam\nregion", color=MUTED, fontsize=7, va="bottom")
ax.scatter(p.plane_angle_deg, p.lv_dist_mm, s=22, color=ORANGE, edgecolor="white", lw=0.8, label=f"index-matched pairs (n={len(p)})", marker="o")
ax.scatter(b.plane_angle_deg, b.lv_dist_mm, s=22, color=BLUE, edgecolor="white", lw=0.8, label=f"best geometric match (n={len(b)})", marker="s")
ax.set_xscale("symlog", linthresh=5); ax.set_yscale("symlog", linthresh=20)
ax.set_xlabel("angle between short-axis planes (deg)"); ax.set_ylabel("LV-centre distance (mm)")
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(O + "supp_pairing.pdf"); plt.close(fig)
# S3 localisation ECDFs
x = pd.read_csv(T + "localisation_external.csv"); cv = pd.read_csv(T + "localisation_cv.csv")
fig, ax = plt.subplots(1, 2, figsize=(7, 2.5))
for (name, v, c, mk) in [("CMR-MULTI CV (n=45)", cv, INK, None)] + [(f"{d} (n={len(g)})", g, col, None) for d, g, col in
                                                                    [("EMIDEC", x[x.dataset == "EMIDEC"], BLUE), ("MyoPS", x[x.dataset == "MyoPS"], ORANGE)]]:
    for k, (col_, a) in enumerate([("centre_err_mm", ax[0]), ("roi_myo_coverage", ax[1])]):
        s = np.sort(v[col_].values * (100 if col_ == "roi_myo_coverage" else 1)); y = np.arange(1, len(s) + 1) / len(s)
        a.step(s, y, where="post", color=c, lw=2, label=name)
ax[0].set_xscale("symlog", linthresh=10); ax[0].set_xlabel("heart-centre error (mm)"); ax[0].set_ylabel("cumulative fraction of scans")
ax[1].axvline(90, color=MUTED, ls="--", lw=0.8); ax[1].text(88, 0.05, "90% coverage", color=MUTED, ha="right", fontsize=7)
ax[1].set_xlabel("myocardium inside 160 mm crop (%)"); ax[0].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(O + "supp_localisation.pdf"); plt.close(fig)
print("ok")
