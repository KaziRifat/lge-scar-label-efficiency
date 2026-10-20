import pandas as pd, numpy as np
import os, sys
T = (sys.argv[1] if len(sys.argv) > 1 else "results/tables").rstrip("/") + "/"
os.makedirs("analysis/out", exist_ok=True)
NM = {"unet": "U-Net", "mt": "Mean Teacher", "unet_sdf": "U-Net + shape prior", "mt_sdf": "MT + shape prior", "unet_nocrop": "U-Net, no heart crop"}
ORD = ["unet", "mt", "unet_sdf", "mt_sdf", "unet_nocrop"]
s = pd.read_csv(T + "summary_ci.csv")
r = pd.read_csv(T + "all_patient_metrics.csv"); r = r[r.fold >= 0]
P = r.groupby(["method", "frac", "j"]).mean(numeric_only=True).reset_index()
out = []
# S-T1 extended metrics
L = []
for fr in sorted(s.frac.unique()):
    sub = s[s.frac == fr].set_index("method")
    ms = [m for m in ORD if m in sub.index]
    for k, m in enumerate(ms):
        x = sub.loc[m]; pp = P[(P.method == m) & (P.frac == fr) & (P.scar_pos == 1)]
        L.append(f"{(str(int(fr*100))+'\\%') if k==0 else ''} & {NM[m]} & {x.iou:.3f} & {pp.precision.median():.3f} & {pp.recall.median():.3f} & "
                 f"{x.vol_abs_err_ml:.1f} & {x.brier:.3f} & {x.slice_sens:.3f} & {x.slice_spec:.3f} \\\\")
    L.append("\\midrule")
open("analysis/out/t_ext.tex", "w").write("\n".join(L[:-1]))
# S-T2 per seed (scar-positive mean Dice) + n folds
L = []
pos = r[r.scar_pos]
g = pos.groupby(["method", "frac", "seed"]).agg(d=("dice", "mean"), nf=("fold", "nunique")).reset_index()
for fr in sorted(g.frac.unique()):
    for m in ORD:
        a = g[(g.method == m) & (g.frac == fr)]
        if not len(a): continue
        cell = {int(sd): f"{row.d:.3f}" + ("" if row.nf == 5 else f" ({row.nf}/5 folds)") for sd, row in a.set_index("seed").iterrows()}
        L.append(f"{int(fr*100)}\\% & {NM[m]} & {cell.get(42,'--')} & {cell.get(43,'--')} & -- \\\\")
open("analysis/out/t_seed.tex", "w").write("\n".join(L))
# S-T3 per-fold mean Dice at 10%, seed 42
L = []
f = pos[(pos.seed == 42)].groupby(["method", "frac", "fold"]).dice.mean().unstack()
for fr in [0.1, 0.25, 1.0]:
    for m in ORD:
        if (m, fr) in f.index:
            v = f.loc[(m, fr)]; L.append(f"{int(fr*100)}\\% & {NM[m]} & " + " & ".join(f"{x:.3f}" for x in v.values) + f" & {v.std(ddof=1):.3f} \\\\")
open("analysis/out/t_fold.tex", "w").write("\n".join(L))
# S-T4 scar-free patients
neg = P[P.scar_pos == 0]
L = []
for fr in sorted(neg.frac.unique()):
    for m in ORD:
        a = neg[(neg.method == m) & (neg.frac == fr)]
        if not len(a): continue
        v = a.fp_vol_ml_on_negative
        L.append(f"{int(fr*100)}\\% & {NM[m]} & {len(a)} & {(v > 0.5).sum()} & {v.median():.2f} & {v.max():.2f} \\\\")
open("analysis/out/t_neg.tex", "w").write("\n".join(L))
# S-T5 CV localisation per fold
cv = pd.read_csv(T + "localisation_cv.csv")
L = [f"{fo} & {len(g_)} & {g_.centre_err_mm.median():.1f} & {g_.centre_err_mm.max():.1f} & {100*g_.roi_myo_coverage.min():.0f} & {(g_.fallback!='none').sum()} \\\\" for fo, g_ in cv.groupby("fold")]
open("analysis/out/t_loccv.tex", "w").write("\n".join(L))
# S-T6 external fallback breakdown
x = pd.read_csv(T + "localisation_external.csv")
L = []
for d, g_ in x.groupby("dataset"):
    fb = g_.fallback
    cat = np.where(fb == "none", "none", np.where(fb.str.contains("component #"), "second component", np.where(fb.str.contains("image centre"), "image centre", "other")))
    for c in ["none", "second component", "image centre"]:
        gg = g_[cat == c]
        if len(gg):
            L.append(f"{d} & {c} & {len(gg)} & {gg.centre_err_mm.median():.1f} & {(gg.roi_myo_coverage < 0.9).sum()} \\\\")
open("analysis/out/t_locext.tex", "w").write("\n".join(L))
# failures
fl = P[(P.scar_pos == 1) & (P.dice < 0.1)].groupby(["method", "frac"]).j.apply(lambda v: sorted(v.astype(int).tolist()))
print(fl)
print(open("analysis/out/t_seed.tex").read()); print(open("analysis/out/t_neg.tex").read()); print(open("analysis/out/t_locext.tex").read()); print(open("analysis/out/t_fold.tex").read())
