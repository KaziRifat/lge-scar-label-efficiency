# %% [markdown]
# # Label-Efficient LGE Myocardial Scar Segmentation: Semi-Supervision, Shape Priors and Multi-Centre External Validation
# **Hardware:** Kaggle **GPU T4 x1**, internet OFF · **Train / 5-fold CV:** official CMR-MULTI LGE SAX (TR + labelled VAL)
# · **External test (frozen 5-fold ensembles):** EMIDEC (incl. scar-free hearts) and MyoPS 2020
#
# ### Study design
# Scar labels are expensive; myocardium contours are cheap. Every training patient keeps its anatomy labels, but only
# 100 / 50 / 25 / 10 % of training patients keep their **scar** labels (nested subsets, patient level).
# | method | role |
# |---|---|
# | `unet` | supervised scar + myocardium heads (lower bound) |
# | `unet_sdf` | + signed-distance shape prior on the myocardium head (anatomy regularisation) |
# | `mt` | Mean Teacher consistency on scar-unlabelled patients |
# | `mt_sdf` | Mean Teacher + shape prior — **reference method** for all paired tests |
#
# Evaluation: 5-fold patient-level CV (every patient tested once), patient-level 3D Dice / IoU / HD95 / ASSD, scar-burden error,
# CCC and Bland–Altman, calibration (ECE, Brier), slice detection; bootstrap 95 % CIs; Wilcoxon + Holm; gap-vs-label-budget test;
# external generalisation incl. false-positive scar on EMIDEC normal hearts; failure analysis by Scar_Quality tertile.
#
# ### v7 pipeline (applies identically to every method)
# * **Two-stage heart-ROI cascade at 1.0 mm**: per-fold myocardium localiser on the full field of view -> 160 x 160 mm
#   heart-centred crop (intensity normalised inside the crop) -> scar model -> pasted back to the full grid for evaluation.
#   v5 segmented 1-3-px-wide scar on a 358 mm field of view and failed on tightly cropped EMIDEC images.
# * Tight-FOV augmentation (EMIDEC-like crops) for localiser and scar model; standard weak/strong Mean Teacher
#   (teacher: weak view, student: 2x intensity augmentation + cutout).
# * Pre-declared exclusion of label errors (scar >= 95 % of myocardium); localisation quality is reported (centre error,
#   % of myocardium inside the ROI) for CV and external data.
# * Label-free localiser: flip TTA, valid-region mask, probability-mass component choice, plausibility fallback (logged).
# * 3 seeds; cascade ablation (`unet_nocrop`: fixed 256 mm image-centred field, no localiser); strict Holm checklist.
#
# ### Dataset findings reported alongside (Cell 3 and the earlier prior runs)
# * CMR-MULTI cine and LGE cases are **different patients**: matching file numbers / ID columns pair scans that are no closer in
#   scanner geometry than random pairs; at most 8/47 LGE scans have any same-session cine.
# * Wall-thickness priors (cine-normative or fixed mm threshold) do not localise scar here (pixel AUROC 0.42–0.48).
#
# ### Run on Kaggle
# Attach official CMR-MULTI (HF download), EMIDEC, MyoPS. **Save Version → Save & Run All**; the grid (225 runs) stops itself at
# 11 h (~3 sessions in total). To resume: Add Input → Notebook Output (previous version) and commit again — finished runs are skipped.

# %%
# ===================== Cell 1 · setup, configuration, resume =====================
import os, sys, re, json, glob, math, time, random, warnings, itertools, shutil, zipfile
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import nibabel as nib
import cv2
from scipy import ndimage as ndi
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")
cv2.setNumThreads(2)

SMOKE = os.environ.get("MOSCAR_SMOKE", "0") == "1"   # tiny synthetic run for code testing only
ON_KAGGLE = Path("/kaggle/input").exists()
INPUT_ROOT = Path(os.environ.get("MOSCAR_INPUT", "/kaggle/input" if ON_KAGGLE else "."))
TMP_ROOT = Path("/kaggle/temp/moscar_extract" if ON_KAGGLE else os.environ.get("MOSCAR_TMP", "./_moscar_extract"))

CFG = dict(
    out_dir="/kaggle/working/moscar" if ON_KAGGLE else "./moscar_out",
    lge_splits=["TR", "VAL", "TST"],      # official CMR-MULTI has SAX_TR / SAX_VAL / SAX_TST; every split WITH labels is used
    cine_splits=["TR", "VAL", "TST"],
    pair_csv=None,                        # optional manual mapping, columns: lge,cine (file names)
    min_paired=15,                        # Gate A: minimum LGE patients with a cine partner
    # ---- label conventions (CMR-MULTI dataset card; CINE and LGE differ!) ----
    lge_lv=1, lge_myo=2, lge_scar=3, lge_rv=4,
    cine_myo=1, cine_lv=2, cine_rv=3,
    cine_T=None, cine_layout=None,        # only needed if cine NIfTI is 3D (frames stacked); 'zmajor' or 'tmajor'
    # ---- preprocessing ----
    spacing=1.0,                          # in-plane resampling (mm); v5 used 1.4 mm -> scar was only 1-3 px wide
    crop=384,                             # full field of view kept for the heart localiser (384 mm)
    # ---- heart-ROI cascade (same for every method) ----
    roi=160,                              # scar model works on a 160 x 160 mm heart-centred crop
    roi_margin=16,                        # training crops are roi + 2*margin and jittered by the random affine
    loc_width=16, loc_iters=1500, loc_down=2,   # per-fold myocardium localiser on 2 mm full-FOV images
    fov_aug_p=0.3,                        # prob. of simulating a tightly cropped field of view (EMIDEC-like) in training
    mt_strong=True,                       # standard Mean Teacher: weak view -> teacher, strong view -> student
    exclude_burden_ge=95.0,               # pre-declared exclusion: scar >= 95 % of myocardium = label error
    # ---- motion pseudo-labels ----
    n_bins=36,                            # angular bins (10 deg)
    flow_win=64,                          # half window (px) around LV for optical flow
    pl_center=0.45, pl_temp=0.20,         # soft label = sigmoid((anomaly - c)/t); 0.10 was too sharp (bimodal labels in v1)
    # ---- pseudo-label prior ----
    # 'thinning' (default): cine-derived NORMATIVE wall-thickness reference (population, unpaired) -> LGE regions that are
    #                       abnormally thin vs that norm become soft scar pseudo-labels. Needs NO cine<->LGE patient pairing.
    # 'motion'            : original MoScar (same-patient cine motion). Needs paired patients — CMR-MULTI does not provide them.
    prior_source="none",                  # 'none' = LGE-only label-efficient study (current paper); 'thinning'/'motion' kept for record
    thin_variant="sector",                # primary: per (base->apex level, angular sector) norm. 'level' / 'abs' are ablations
    thin_levels=5, thin_bins=36,
    norm_lvef_min=50.0,                   # normative cine cohort: LVEF >= this (falls back to all cine if < 20 qualify)
    thin_abs_lo=4.0, thin_abs_hi=7.0,     # 'abs' ablation (no cine): anomaly 1 at <=4 mm, 0 at >=7 mm (5.5 mm clinical cut-off)
    motion_source="seg",                  # 'seg' = wall thickening from cine ED/ES labels (primary), 'flow', 'combo'
    angle_mirror=False, z_flip=False,     # geometry conventions; Gate B prints diagnostics for both — change only with evidence
    continue_if_gate_b_fails=False,       # v1 lost 11 h training on a failed Gate B; now the notebook stops instead
    # ---- training ----
    width=32, batch=16, lr=1e-3, wd=1e-5,
    iters=3000, val_every=150, patience=8, warmup_frac=0.2,
    min_iter_frac=0.5,                    # no early stop / no checkpoint before this fraction (v1 locked in empty models at it=150)
    scar_oversample=0.5,                  # fraction of each labelled mini-batch drawn from slices that contain scar (all methods)
    w_motion=1.0, w_mt=1.0, w_sdf=0.1, w_myo=1.0, ema=0.99, conf_gamma=1.0,
    amp=True, tta=True,
    folds=5, n_val=4, seeds=[42, 43, 44],  # 3 seeds: effects of 0.01-0.03 Dice need more than one seed
    label_fracs=[1.0, 0.5, 0.25, 0.1],
    curve_methods=["unet", "mt", "mt_sdf"],
    ref_method="mt_sdf",                  # method all paired tests compare against (Mean Teacher + anatomical shape prior)
    fig_methods=["unet", "mt", "mt_sdf"], # methods shown in qualitative / calibration / burden figures
    ablation_methods=["unet_sdf"],        # isolates the shape prior without Mean Teacher
    nocrop_methods=["unet_nocrop"],       # cascade ablation: same resolution, fixed image-centre field of view, no localiser
    nocrop_fracs=[0.1, 0.25, 1.0], nocrop_size=256, nocrop_seeds=[42],
    ablation_fracs=[0.25, 0.1],
    time_budget_h=11.0,                   # stop the grid cleanly before Kaggle's 12 h limit
    # 'pilot' = 3 folds x {25%,10%} x {unet, mt, moscar, moscar_shuffled} (~3 h) -> go/no-go; 'full' = everything (resumes pilot)
    stage="full",                         # the study needs the full grid (~70 runs, one 11 h commit); 'pilot' still available
    pilot_folds=[0, 1, 2], pilot_fracs=[0.25, 0.1], pilot_methods=["unet", "mt", "mt_sdf"],
    # ---- external test ----
    ext_methods=["unet", "unet_sdf", "mt", "mt_sdf"],
    ext_fp_ml=0.5,                        # a normal heart counts as false-positive if predicted scar > this (mL)
    n_boot=2000,
)
if SMOKE:
    CFG.update(seeds=[42, 43], nocrop_size=128, crop=160, roi=96, roi_margin=8, loc_width=8, loc_iters=30, width=8, batch=4, iters=40, val_every=10, patience=2, folds=2, n_val=1, stage="full",
               label_fracs=[1.0, 0.5], ablation_fracs=[0.5], n_boot=100, min_paired=4,
               out_dir=os.environ.get("MOSCAR_OUT", "./moscar_smoke_out"), tta=False)

OUT = Path(CFG["out_dir"]); OUT.mkdir(parents=True, exist_ok=True)
VER = "v7"                                # bump when training/eval logic changes; old runs are then ignored, not resumed
RUNS, PROBS, EXTDIR = OUT / f"runs_{VER}", OUT / f"probs_{VER}", OUT / f"external_{VER}"

# ---- resume across Kaggle sessions: copy a previous version's output (added as input) back into /kaggle/working ----
def find_previous_output():
    if not INPUT_ROOT.exists():
        return None
    best = None
    for dp, dns, fns in os.walk(INPUT_ROOT, followlinks=True):
        p = Path(dp)
        if "config.json" in fns and (p / RUNS.name).is_dir() and p.resolve() != OUT.resolve():
            n = len(list((p / RUNS.name).glob("*/done.json")))
            if best is None or n > best[1]:
                best = (p, n)
        if p.name.lower().startswith(("lge_multi", "cine_multi")):
            dns[:] = []                                           # do not descend into image folders
    return best

prev = find_previous_output()
n_here = len(list((RUNS).glob("*/done.json"))) if (RUNS).exists() else 0
if prev and prev[1] > n_here:
    print(f"resuming: copying {prev[1]} finished runs from {prev[0]}")
    shutil.copytree(prev[0], OUT, dirs_exist_ok=True)
for d_ in [OUT / "cache", OUT / "figs", OUT / "tables", RUNS, PROBS, EXTDIR]:
    d_.mkdir(exist_ok=True)

REF, FIG3 = CFG["ref_method"], CFG["fig_methods"]
NOPRIOR = CFG["prior_source"] == "none"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = CFG["amp"] and DEV.type == "cuda"
if ON_KAGGLE and DEV.type != "cuda" and not SMOKE:
    raise RuntimeError("No GPU visible. Settings → Accelerator → GPU T4 x1, then restart the session.")

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(42)
torch.backends.cudnn.benchmark = True
print(f"device={DEV}  amp={USE_AMP}  smoke={SMOKE}  out={OUT}")
if DEV.type == "cuda":
    print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
json.dump(CFG, open(OUT / "config.json", "w"), indent=2)

def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / "figs" / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.savefig(OUT / "figs" / f"{name}.pdf", bbox_inches="tight")
    plt.show(); plt.close("all")

# %%
# ===================== Cell 2 · automatic dataset discovery (CMR-MULTI, EMIDEC, MyoPS) =====================
def is_nii(p):
    n = p.name.lower()
    return n.endswith(".nii") or n.endswith(".nii.gz")

def scan(bases):
    """All NIfTI files and directories under the given bases."""
    niis, dirs, zips = [], [], []
    for b in bases:
        b = Path(b)
        if not b.exists():
            continue
        for dp, dns, fns in os.walk(b, followlinks=True):
            p = Path(dp)
            if p.name == "moscar" and "config.json" in fns:      # previous notebook outputs
                dns[:] = []; continue
            dns[:] = [d for d in dns if not d.startswith(".") and d != "__MACOSX"]   # .cache / .git of HF downloads
            fns = [f for f in fns if not f.startswith(".")]
            dirs.append(p)
            for f in fns:
                q = p / f
                if is_nii(q):
                    niis.append(q)
                elif f.lower().endswith(".zip"):
                    zips.append(q)
    return niis, dirs, zips

def extract_all(zips, dest):
    """Extract zips (and zips inside them) into dest/<zip stem>/. Idempotent."""
    dest.mkdir(parents=True, exist_ok=True)
    todo, seen = list(zips), set()
    while todo:
        z = todo.pop()
        if z in seen:
            continue
        seen.add(z)
        out = dest / re.sub(r"[^A-Za-z0-9_.-]", "_", z.stem)
        if not (out / ".done").exists():
            try:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(out)
                (out / ".done").write_text("ok")
                print(f"  extracted {z.name} -> {out}")
            except Exception as e:
                print(f"  could not extract {z}: {e}"); continue
        todo += [q for q in out.rglob("*.zip") if q not in seen]

NIIS, DIRS, ZIPS = scan([INPUT_ROOT])
if ZIPS:
    print(f"found {len(ZIPS)} zip file(s) in inputs; extracting to {TMP_ROOT}")
    extract_all(ZIPS, TMP_ROOT)
    n2, d2, _ = scan([TMP_ROOT])
    NIIS += n2; DIRS += d2
print(f"scanned inputs: {len(NIIS)} NIfTI files")

def nii_list(d):
    d = Path(d)
    return sorted([p for p in d.iterdir() if is_nii(p)]) if d.exists() else []

STRIP = r"(image|images|img|anno|annotation|label|labels|seg|mask|gt|_0000)"
def norm_stem(name):
    s = name.lower().replace(".nii.gz", "").replace(".nii", "")
    s = re.sub(STRIP, "", s)
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")

def pair_img_anno(seq_dir):
    imgs, anns = nii_list(seq_dir / "image"), nii_list(seq_dir / "anno")
    amap = {norm_stem(a.name): a for a in anns}
    byname = {a.name: a for a in anns}
    return [(im, byname.get(im.name) or amap.get(norm_stem(im.name))) for im in imgs]

def split_of(p):
    """'SAX_TR' / 'SAX_VAL' / 'SAX_TST' for a file .../SAX_xx/image/<file>."""
    return Path(p).parent.parent.name

def disp(p):
    return f"{split_of(p)}/{Path(p).name}"

def fid(p):
    """Stable cache id for a file (split + name + size): caches never mix up files from different dataset copies."""
    import hashlib
    p = Path(p)
    return hashlib.sha1(f"{disp(p)}|{p.stat().st_size}".encode()).hexdigest()[:12]

def seq_roots(seq):
    return [d for d in DIRS if d.name.lower() == f"{seq}_multi"]

def sax_dirs(root, splits):
    out = []
    for sp in splits:
        d = next((c for c in root.iterdir() if c.is_dir() and c.name.lower() == f"sax_{sp.lower()}"), None)
        if d is not None and (d / "image").is_dir():
            out.append(d)
    return out

def collect(root, splits, labelled_only):
    files = []
    for d in sax_dirs(root, splits):
        prs = pair_img_anno(d)
        files += [(i, a) for i, a in prs if a is not None] if labelled_only else prs
    return files

lge_roots = seq_roots("lge")
if not lge_roots:
    print("directories seen (first 40):", [str(d) for d in DIRS[:40]])
    raise FileNotFoundError("CMR-MULTI not found: need .../LGE_MULTI/SAX_*/{image,anno} and .../CINE_MULTI/SAX_*/{image,anno}.")
# several copies attached (e.g. an old Kaggle re-upload + the official HF download)? use the one with most labelled LGE
LGE_ROOT = max(lge_roots, key=lambda r: (len(collect(r, CFG["lge_splits"], True)), any(r.glob("dataset_lge*.xlsx"))))
cine_roots = seq_roots("cine")
CINE_ROOT = next((r for r in cine_roots if r.parent == LGE_ROOT.parent),
                 max(cine_roots, key=lambda r: len(collect(r, CFG["cine_splits"], False))) if cine_roots else None)
if CINE_ROOT is None:
    raise FileNotFoundError("CINE_MULTI folder not found next to LGE_MULTI.")
if len(lge_roots) > 1:
    print("NOTE: several LGE_MULTI copies attached:", [str(r) for r in lge_roots], "-> using", LGE_ROOT)
print("LGE  root:", LGE_ROOT, "| splits:", [d.name for d in sax_dirs(LGE_ROOT, CFG["lge_splits"])])
print("CINE root:", CINE_ROOT, "| splits:", [d.name for d in sax_dirs(CINE_ROOT, CFG["cine_splits"])])
lge_files = collect(LGE_ROOT, CFG["lge_splits"], labelled_only=True)      # only labelled LGE cases are used
cine_files = collect(CINE_ROOT, CFG["cine_splits"], labelled_only=False)

def is_lfs_pointer(p):
    try:
        if p.stat().st_size > 2048:
            return False
        return open(p, "rb").read(40).startswith(b"version https://git-lfs")
    except Exception:
        return False
if lge_files and is_lfs_pointer(lge_files[0][0]):
    raise RuntimeError("The CMR-MULTI .nii files are Git-LFS pointer stubs, not images. Download with "
                       "`huggingface-cli download TaipingQu/CMR-MULTI --repo-type dataset` (or `git lfs pull`) and re-upload.")

for nm, fl in [("LGE", lge_files), ("CINE", cine_files)]:
    c = Counter(split_of(i) for i, _ in fl)
    ca = Counter(split_of(i) for i, a in fl if a is not None)
    print(f"{nm} SAX: " + ", ".join(f"{k}: {c[k]} images ({ca[k]} labelled)" for k in sorted(c)))
print("example LGE files :", [disp(p) for p, _ in lge_files[:4]])
print("example CINE files:", [disp(p) for p, _ in cine_files[:4]])
if len({p.name for p, _ in lge_files}) < len(lge_files):
    print("NOTE: some LGE file names repeat across splits; they are kept apart by split (TR/VAL/TST).")

# small JSON side files of the official release (slice selection info etc.) — printed so pairing hints are visible
for js_ in sorted(list(CINE_ROOT.glob("*.json")) + list(LGE_ROOT.glob("*.json"))):
    try:
        txt = js_.read_text(encoding="utf-8", errors="replace")
        print(f"--- {js_.name} ({len(txt)} chars): {txt[:500]}{' ...' if len(txt) > 500 else ''}")
    except Exception as e:
        print("could not read", js_, e)

# ---------- EMIDEC: Case_[N|P]xxx images + contours ----------
def looks_like_label(p):
    try:
        a = np.asarray(nib.load(str(p)).dataobj)
        u = np.unique(a[::2, ::2])
        return len(u) <= 12 and np.allclose(u, np.round(u))
    except Exception:
        return False

def find_emidec():
    groups = defaultdict(list)
    for p in NIIS:
        if "_multi" in str(p).lower():                    # never pick up CMR-MULTI files
            continue
        m = re.search(r"case_([np])(\d+)", str(p).lower())
        if m and "myops" not in p.name.lower():
            groups[(m.group(1).upper(), int(m.group(2)))].append(p)
    pairs = []
    for (c, n), ps in sorted(groups.items()):
        ps = list(dict.fromkeys(ps))
        hint = [p for p in ps if re.search(r"(contour|label|mask|gt|seg)", (p.parent.name + "_" + p.name).lower())]
        imgs = [p for p in ps if p not in hint]
        if len(hint) >= 1 and len(imgs) >= 1:
            pairs.append((f"Case_{c}{n:03d}", imgs[0], hint[0]))
        elif len(ps) >= 2:
            labs = [p for p in ps if looks_like_label(p)]
            ims = [p for p in ps if p not in labs]
            if labs and ims:
                pairs.append((f"Case_{c}{n:03d}", ims[0], labs[0]))
    return pairs

# ---------- MyoPS 2020: myops_*_<id>_DE.nii.gz + myops_*_<id>_gd.nii.gz ----------
def find_myops():
    imgs, gds = {}, {}
    for p in NIIS:
        n = p.name.lower()
        if "myops" not in n and "myops" not in str(p.parent).lower():
            continue
        ids = re.findall(r"(\d{3})", n)
        if not ids:
            continue
        k = int(ids[-1])
        if re.search(r"(_de\b|_de\.|_lge)", n):
            imgs.setdefault(k, p)
        elif re.search(r"(_gd|gd\.|_label|_seg)", n):
            gds.setdefault(k, p)
    return [(f"myops_{k}", imgs[k], gds[k]) for k in sorted(imgs) if k in gds]

EXT_FILES = {"EMIDEC": find_emidec(), "MyoPS": find_myops()}
for nm, lst in EXT_FILES.items():
    print(f"{nm}: {len(lst)} labelled LGE cases found" + (f", e.g. {lst[0][1].name} + {lst[0][2].name}" if lst else
          "  (external test for this dataset will be skipped)"))
if EXT_FILES["MyoPS"] and len(EXT_FILES["MyoPS"]) <= 25:
    print("  note: only the MyoPS training labels were found; test20 labels are in MyoPS2020_EvaluateByYouself.zip if available.")

def read_meta(seq_root):
    """All xlsx files of a sequence (official release: dataset_train/valid/test or dataset_lge*), sheets concatenated."""
    xs = sorted(q for q in seq_root.glob("*.xlsx") if not q.name.startswith((".", "~")))
    sheets = defaultdict(list)
    for x in xs:
        try:
            for sh, df in pd.read_excel(x, sheet_name=None).items():
                df = df.copy(); df["_xlsx"] = x.name
                sheets[str(sh)].append(df)
        except Exception as e:
            print("could not read", x, e)
    if xs:
        print(f"  {seq_root.name}: metadata from {[x.name for x in xs]}")
    return {k: pd.concat(v, ignore_index=True) for k, v in sheets.items()}

LGE_META = read_meta(LGE_ROOT)
CINE_META = read_meta(CINE_ROOT)
for nm, m in [("LGE", LGE_META), ("CINE", CINE_META)]:
    for sh, df in m.items():
        print(f"{nm} sheet {sh!r}: {df.shape}, columns={list(df.columns)[:12]}")

def sax_sheet(meta):
    for k in meta:
        if "sax" in str(k).lower():
            return meta[k]
    return None

def meta_lookup(df, fname, col_pred):
    """Return {column: value} for the row whose image_path matches the file. fname may be a Path (split-aware)
    or a bare file name."""
    if df is None:
        return {}
    pcol = next((c for c in df.columns if "image" in str(c).lower() and "path" in str(c).lower()), None)
    if pcol is None:
        return {}
    paths = df[pcol].astype(str).str.replace("\\", "/", regex=False)
    hit = df.iloc[0:0]
    if isinstance(fname, Path):
        sp, nm_ = split_of(fname), fname.name
        hit = df[paths.str.endswith(f"{sp}/image/{nm_}")]
        if not len(hit):
            hit = df[paths.str.contains(sp, regex=False) & paths.str.endswith(nm_)]
        if not len(hit) and (paths.str.endswith(nm_)).sum() == 1:
            hit = df[paths.str.endswith(nm_)]
        fname = nm_
    if not len(hit):
        hit = df[paths.str.endswith(fname)]
        if len(hit) > 1:
            hit = hit.iloc[0:0]                                   # ambiguous across splits -> no match
    if not len(hit):
        cand_ = df[paths.map(lambda s: norm_stem(Path(s).name)) == norm_stem(fname)]
        hit = cand_ if len(cand_) == 1 else df.iloc[0:0]
    if not len(hit):
        return {}
    row = hit.iloc[0]
    return {c: row[c] for c in df.columns if col_pred(str(c))}

# %%
# ===================== Cell 3 · GATE A: cine <-> LGE patient pairing =====================
SEQ_TOKENS = r"(cine|lge|psir|sax|sa|tr|2ch|4ch|short|axis|de|mag)"
def key_full(name):
    s = norm_stem(name)
    s = re.sub(SEQ_TOKENS, "", s)
    return re.sub(r"_+", "_", s).strip("_")
def key_digits(name):
    return tuple(int(x) for x in re.findall(r"\d+", norm_stem(name))) or None
def key_longest(name):
    ds = re.findall(r"\d+", norm_stem(name))
    return int(max(ds, key=len)) if ds else None

def split_tag(p):
    return split_of(p).lower().replace("sax_", "")

def try_strategy(keyf):
    cmap = defaultdict(list)
    for i, (p, _) in enumerate(cine_files):
        k = keyf(p.name)
        if k is not None and k != "":
            cmap[(split_tag(p), k)].append(i)
    pairs = {}
    for j, (p, _) in enumerate(lge_files):
        k = keyf(p.name)
        if k is not None and k != "" and len(cmap.get((split_tag(p), k), [])) == 1:
            pairs[j] = cmap[(split_tag(p), k)][0]
    used = Counter(pairs.values())
    return {j: i for j, i in pairs.items() if used[i] == 1}

strategies = {"full_name": key_full, "all_digit_runs": key_digits, "longest_digit_run": key_longest}

ID_COL = r"(id|patient|case|subject|name|编号|序号|病例|号)"
def norm_id(v):
    t = str(v).strip().lower()
    if t in ("", "nan", "none"):
        return None
    d = re.findall(r"\d+", t)
    return re.sub(r"[^a-z]", "", t) + "|" + "_".join(str(int(x)) for x in d) if d else t

def id_column_strategy(verbose=True):
    """Match LGE and CINE through ID-like columns of the xlsx SAX sheets — any LGE column x any CINE column
    (CMR-MULTI uses '编号' in LGE and 'patient_id' in CINE, so same-name matching is not enough)."""
    dl, dc = sax_sheet(LGE_META), sax_sheet(CINE_META)
    if dl is None or dc is None:
        return {}, None
    cl = [c for c in dl.columns if re.search(ID_COL, str(c).lower()) and "path" not in str(c).lower()]
    cc = [c for c in dc.columns if re.search(ID_COL, str(c).lower()) and "path" not in str(c).lower()]
    if verbose:
        for nm, df, cols in [("LGE", dl, cl), ("CINE", dc, cc)]:
            for c in cols:
                print(f"    {nm} id column {c!r}: first values {df[c].astype(str).head(6).tolist()}")
    best, best_cols = {}, None
    for c1 in cl:
        for c2 in cc:
            cm = defaultdict(list)
            for i, (p, _) in enumerate(cine_files):
                v = norm_id(meta_lookup(dc, p, lambda x: x == c2).get(c2))
                if v is not None:
                    cm[(split_tag(p), v)].append(i)
            pr = {}
            for j, (p, _) in enumerate(lge_files):
                v = norm_id(meta_lookup(dl, p, lambda x: x == c1).get(c1))
                if v is not None and len(cm.get((split_tag(p), v), [])) == 1:
                    pr[j] = cm[(split_tag(p), v)][0]
            if len(pr) > len(best):
                best, best_cols = pr, (c1, c2)
    return best, best_cols

# ---------- data-driven verification: same exam => same scanner geometry and same heart ----------
V_APEX = np.array([-1.0, 1.0, -1.0]) / np.sqrt(3)   # LV long axis base->apex, roughly, in RAS world
def unit_normal(aff):
    n = np.cross(aff[:3, 0], aff[:3, 1]); n = n / (np.linalg.norm(n) + 1e-9)
    return -n if np.dot(n, V_APEX) < 0 else n

def geo_features(lab, aff, zooms, lv_id, myo_ids):
    vox = float(np.prod(zooms[:3])) / 1000.0
    lv = lab == lv_id
    myo = np.isin(lab, myo_ids)
    if lv.sum() < 20 or myo.sum() < 20:
        return None
    idx = np.argwhere(lv).mean(0)
    c = aff[:3, :3] @ idx[:3] + aff[:3, 3]
    return dict(n=unit_normal(aff), c=c, vmyo=myo.sum() * vox, vlv=lv.sum() * vox)

def lge_geo(j):
    im = nib.load(str(lge_files[j][1]))
    lab = np.round(np.asarray(im.dataobj)).astype(np.int16)
    lab = lab[..., 0] if lab.ndim == 4 else lab
    return geo_features(lab, im.affine, im.header.get_zooms(), CFG["lge_lv"], [CFG["lge_myo"], CFG["lge_scar"]])

def cine_geo(i):
    pa = cine_files[i][1]
    if pa is None:
        return None
    im = nib.load(str(pa))
    lab = np.round(np.asarray(im.dataobj)).astype(np.int16)
    if lab.ndim == 4:                                     # pick ED = frame with the largest LV cavity
        lvv = (lab == CFG["cine_lv"]).reshape(-1, lab.shape[-1]).sum(0)
        lab = lab[..., int(np.argmax(lvv))]
    return geo_features(lab, im.affine, im.header.get_zooms(), CFG["cine_lv"], [CFG["cine_myo"]])

def pair_cost(fl, fc, geo_ok):
    ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(fl["n"], fc["n"]))))))
    dist = float(np.linalg.norm(fl["c"] - fc["c"]))
    dmyo = abs(math.log(fl["vmyo"] / fc["vmyo"]))
    dlv = abs(math.log(fl["vlv"] / fc["vlv"]))
    cost = (ang / 5 + dist / 15 + dmyo / 0.2) if geo_ok else (dmyo / 0.2 + dlv / 0.3)
    return cost, ang, dist, dmyo, dlv

def verify_pairs(cand):
    from scipy.optimize import linear_sum_assignment
    t0 = time.time()
    GL = {j: lge_geo(j) for j in range(len(lge_files))}
    GC = {i: cine_geo(i) for i in range(len(cine_files))}
    GL = {k: v for k, v in GL.items() if v is not None}; GC = {k: v for k, v in GC.items() if v is not None}
    cn = np.stack([v["c"] for v in GL.values()]); nn_ = np.stack([v["n"] for v in GL.values()])
    spread_mm = float(np.linalg.norm(cn - cn.mean(0), axis=1).mean())
    spread_deg = float(np.degrees(np.arccos(np.clip(np.abs(nn_ @ nn_.mean(0) / np.linalg.norm(nn_.mean(0))), 0, 1))).mean())
    geo_ok = spread_mm > 8 and spread_deg > 2
    print(f"  geometry features from {len(GL)} LGE + {len(GC)} CINE label maps in {time.time()-t0:.0f}s; "
          f"between-patient spread: LV position {spread_mm:.1f} mm, plane angle {spread_deg:.1f} deg "
          f"-> scanner geometry {'INFORMATIVE' if geo_ok else 'NOT informative (affines look normalised); using volumes only'}")
    J, I = sorted(GL), sorted(GC)
    C = np.array([[pair_cost(GL[j], GC[i], geo_ok)[0] for i in I] for j in J])
    rows = []
    for j, i in cand.items():
        if j in GL and i in GC:
            cst, ang, dist, dmyo, dlv = pair_cost(GL[j], GC[i], geo_ok)
            rows.append(dict(lge=disp(lge_files[j][0]), cine=disp(cine_files[i][0]), cost=cst, plane_angle_deg=ang,
                             lv_dist_mm=dist, myo_vol_ratio=math.exp(dmyo), rank_among_cines=int((C[J.index(j)] < cst).sum()) + 1))
    cand_df = pd.DataFrame(rows)
    mask = np.ones_like(C, bool)
    for j, i in cand.items():
        if j in GL and i in GC:
            mask[J.index(j), I.index(i)] = False
    null = C[mask]
    q = {p_: float(np.percentile(null, p_)) for p_ in (1, 5, 10, 25, 50)}
    if len(cand_df):
        print(f"  candidate pairs: median cost {cand_df.cost.median():.2f}, median plane angle {cand_df.plane_angle_deg.median():.1f} deg, "
              f"median LV distance {cand_df.lv_dist_mm.median():.1f} mm, median myo-volume ratio {cand_df.myo_vol_ratio.median():.2f}, "
              f"median rank of the named partner among {len(I)} cines = {cand_df.rank_among_cines.median():.0f}")
        print(f"  unpaired (null) combinations: cost percentiles 1/5/10/50 = {q[1]:.2f}/{q[5]:.2f}/{q[10]:.2f}/{q[50]:.2f}")
        cand_df.to_csv(OUT / "tables" / "pairing_verification.csv", index=False)
    verified = len(cand_df) > 0 and cand_df.cost.median() < q[5] and (cand_df.cost < q[10]).mean() >= 0.7
    # rank of the named partner: same-exam pairs rank ~1; random pairs rank ~N/2
    random_like = len(cand_df) > 0 and cand_df.rank_among_cines.median() > 0.25 * len(I)
    # physically defined same-exam criterion (not tuned on scar labels): one scanner session keeps the
    # short-axis plane and the heart's position, so plane angle < 5 deg and LV-centre distance < 20 mm.
    r_, c_ = linear_sum_assignment(C)
    strict, best_rows = {}, []
    for a_, b_ in zip(r_, c_):
        j, i = J[a_], I[b_]
        cst, ang, dist, dmyo, dlv = pair_cost(GL[j], GC[i], geo_ok)
        n_ok = sum(1 for i2 in I if (lambda t: t[1] < 5 and t[2] < 20)(pair_cost(GL[j], GC[i2], geo_ok)))
        ok = geo_ok and ang < 5 and dist < 20 and math.exp(dmyo) < 1.5 and n_ok == 1
        if ok:
            strict[j] = i
        best_rows.append(dict(lge=disp(lge_files[j][0]), best_cine=disp(cine_files[i][0]), plane_angle_deg=round(ang, 1),
                              lv_dist_mm=round(dist, 1), myo_vol_ratio=round(math.exp(dmyo), 2),
                              n_cines_within_5deg_20mm=n_ok, same_exam=ok))
    best_df = pd.DataFrame(best_rows).sort_values(["same_exam", "plane_angle_deg"], ascending=[False, True])
    best_df.to_csv(OUT / "tables" / "pairing_best_geometry_match.csv", index=False)
    if geo_ok:
        print(f"  best geometric partner per LGE scan (one-to-one); same-exam = plane < 5 deg, LV centre < 20 mm, "
              f"myo volume ratio < 1.5, unique:")
        print(best_df.head(12).to_string(index=False))
        print(f"  LGE scans with a same-exam cine partner: {len(strict)}/{len(J)}")
    return verified, geo_ok, strict, cand_df, q, random_like

PAIR, PAIR_STATUS = {}, "none"
if CFG["pair_csv"] and Path(CFG["pair_csv"]).exists():
    pdf = pd.read_csv(CFG["pair_csv"])
    lidx = {**{p.name: j for j, (p, _) in enumerate(lge_files)}, **{disp(p): j for j, (p, _) in enumerate(lge_files)}}
    cidx = {**{p.name: i for i, (p, _) in enumerate(cine_files)}, **{disp(p): i for i, (p, _) in enumerate(cine_files)}}
    PAIR = {lidx[r.lge]: cidx[r.cine] for r in pdf.itertuples() if r.lge in lidx and r.cine in cidx}
    PAIR_STATUS = "manual csv"
    print(f"manual pair_csv: {len(PAIR)} pairs")
else:
    results = {nm: try_strategy(f) for nm, f in strategies.items()}
    results["xlsx_id_columns"], idcols = id_column_strategy()
    for nm, r in results.items():
        print(f"  strategy {nm:20s}: {len(r):3d}/{len(lge_files)} LGE cases matched one-to-one"
              + (f"  (columns {idcols})" if nm == "xlsx_id_columns" and idcols else ""))
    # prefer an explicit patient-ID match over file-name numbers (numbers may just be per-folder serials)
    order_ = ["xlsx_id_columns", "full_name", "all_digit_runs", "longest_digit_run"]
    best_nm = max(order_, key=lambda k: (len(results[k]) >= 0.8 * len(lge_files), len(results[k]), -order_.index(k)))
    cand = results[best_nm]
    print("candidate strategy:", best_nm)
    print("\nVerifying candidate pairs from the images' own geometry and anatomy (same exam => same scanner frame, same heart):")
    verified, geo_ok, hung, cand_df, q, random_like = verify_pairs(cand)
    agree = sum(hung.get(j) == i for j, i in cand.items())
    print(f"  same-exam geometric matches: {len(hung)}; agreement with candidate pairs: {agree}/{len(cand)}")
    if verified:
        PAIR, PAIR_STATUS = cand, f"{best_nm} (verified by geometry/anatomy)"
    elif geo_ok and len(hung) >= CFG["min_paired"]:
        PAIR, PAIR_STATUS = hung, "same-exam geometry match (file-name pairing REJECTED)"
        print("  -> the file-name/ID pairing is NOT supported by the data; using same-exam geometry matches instead.")
    elif geo_ok and random_like:
        PAIR, PAIR_STATUS = {}, f"{best_nm} REJECTED (named partners rank like random cines)"
        print(f"  -> REJECTED: with informative scanner geometry, the named cine partners look no closer than random "
              f"cines, and only {len(hung)} LGE scans have any same-exam cine partner.")
    else:
        PAIR, PAIR_STATUS = cand, f"{best_nm} (UNVERIFIED — Gate B decides)"
        print("  -> pairing could not be verified from the data. Treat every downstream result as provisional.")
    pd.DataFrame([{"lge": disp(lge_files[j][0]), "cine": disp(cine_files[i][0])} for j, i in hung.items()]).to_csv(
        OUT / "tables" / "pairs_geometry_hungarian.csv", index=False)

match_rate = len(PAIR) / max(1, len(lge_files))
print(f"\nPAIRING: {PAIR_STATUS}\nMATCH RATE = {match_rate*100:.1f}%  ({len(PAIR)}/{len(lge_files)} LGE patients have a cine partner)")
for j, i in list(PAIR.items())[:8]:
    print(f"   {disp(lge_files[j][0]):40s} <-> {disp(cine_files[i][0])}")
pd.DataFrame([{"lge": disp(lge_files[j][0]), "cine": disp(cine_files[i][0])} for j, i in PAIR.items()]).to_csv(
    OUT / "tables" / "pairs_used.csv", index=False)
if CFG["prior_source"] == "none":
    print("\nLGE-only study: cine is not used for training. The pairing audit above is reported as a DATASET FINDING "
          "(CMR-MULTI cine and LGE cases are different patients).")
elif CFG["prior_source"] != "motion":
    print(f"\nprior_source = {CFG['prior_source']!r}: cine<->LGE patient pairing is NOT required. Cine is used only as an "
          f"unpaired population reference (normative wall thickness). The pairing analysis above is kept as a dataset fact.")
elif len(PAIR) < CFG["min_paired"]:
    raise RuntimeError(
        f"GATE A FAILED (stopped on purpose, not a bug): only {len(PAIR)} LGE patients have a verified cine partner. "
        f"MoScar needs cine and LGE from the SAME patient. Ask the CMR-MULTI organisers (tpqu@baai.ac.cn) for the "
        f"LGE<->CINE patient mapping; if you get it, save it as a CSV with columns lge,cine and set CFG['pair_csv'].")
if CFG["prior_source"] == "motion" and match_rate < 0.9:
    print("WARNING: match rate < 90%. Unpaired LGE patients still train/test normally but receive no motion supervision.")

# %%
# ===================== Cell 4 · LGE preprocessing (resample + centre crop, cached) =====================
V_APEX = np.array([-1.0, 1.0, -1.0]) / np.sqrt(3)   # LV long axis base->apex, roughly, in RAS world

def load_nii(p):
    im = nib.load(str(p))
    a = np.asarray(im.dataobj).astype(np.float32)
    while a.ndim > 3 and a.shape[-1] == 1 and a.ndim > 3:
        a = a[..., 0]
    return a, tuple(float(z) for z in im.header.get_zooms()), im.affine

def plane_frame(aff):
    c0 = aff[:3, 0] / (np.linalg.norm(aff[:3, 0]) + 1e-9)
    c1 = aff[:3, 1] / (np.linalg.norm(aff[:3, 1]) + 1e-9)
    n = np.cross(c0, c1); n /= (np.linalg.norm(n) + 1e-9)
    if np.dot(n, V_APEX) < 0:
        n = -n
    return c0, c1, n

def slice_positions(aff, nz):
    """Physical slice position along the common apex-ward normal."""
    _, _, n = plane_frame(aff)
    return np.array([np.dot(aff[:3, :3] @ np.array([0, 0, k]) + aff[:3, 3], n) for k in range(nz)])

def resample2d(s, sp, order):
    r = max(1, int(round(s.shape[0] * sp[0] / CFG["spacing"])))
    c = max(1, int(round(s.shape[1] * sp[1] / CFG["spacing"])))
    return cv2.resize(s, (c, r), interpolation=cv2.INTER_LINEAR if order else cv2.INTER_NEAREST)

def crop_pad(s, C):
    out = np.zeros((C, C), s.dtype)
    H, W = s.shape
    y0, x0 = max(0, (H - C) // 2), max(0, (W - C) // 2)
    oy, ox = max(0, (C - H) // 2), max(0, (C - W) // 2)
    h, w = min(C, H), min(C, W)
    out[oy:oy + h, ox:ox + w] = s[y0:y0 + h, x0:x0 + w]
    return out

def norm_intensity(v):
    lo, hi = np.percentile(v, [0.5, 99.5])
    return np.clip((v - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)

def prep_volume(pi, pa, cache_key, mapper=None):
    """Load an LGE stack, normalise, resample to CFG spacing, centre crop. Labels mapped to the common code
    1=LV cavity, 2=myocardium (non-scar), 3=scar, 4=RV cavity, 0=other. Cached."""
    f = OUT / "cache" / f"{cache_key}.npz"
    if f.exists():
        d_ = dict(np.load(f, allow_pickle=True))
        if "valid" in d_:
            return d_
    a, zooms, aff = load_nii(pi)
    if a.ndim == 2:
        a = a[..., None]
    lab = load_nii(pa)[0] if pa is not None else np.zeros_like(a)
    if lab.ndim == 2:
        lab = lab[..., None]
    lab = np.round(lab).astype(np.int32)
    if mapper is not None:
        lab = mapper(lab)
    if lab.shape != a.shape:
        raise ValueError(f"{pi.name}: image {a.shape} vs label {lab.shape}")
    nz = a.shape[2]
    a = norm_intensity(a)
    C = CFG["crop"]
    img = np.stack([crop_pad(resample2d(a[..., k], zooms, 1), C) for k in range(nz)])
    lb = np.stack([crop_pad(resample2d(lab[..., k].astype(np.float32), zooms, 0), C) for k in range(nz)]).astype(np.uint8)
    valid = crop_pad(resample2d(np.ones(a.shape[:2], np.float32), zooms, 1), C) > 0.5     # real pixels vs zero padding
    pos = slice_positions(aff, nz)
    d = dict(img=img.astype(np.float16), lab=lb, valid=valid, pos=pos, aff=aff, zsp=float(zooms[2]) if len(zooms) > 2 else 8.0,
             name=disp(pi) if split_of(pi).lower().startswith("sax") else pi.name)
    np.savez_compressed(f, **d)
    return d

def prep_lge(j):
    return prep_volume(*lge_files[j], f"lge_{fid(lge_files[j][0])}")

t0 = time.time()
LGE = {j: prep_lge(j) for j in range(len(lge_files))}
print(f"LGE cached for {len(LGE)} patients in {time.time()-t0:.0f}s")

def masks(lab):
    return dict(lv=lab == CFG["lge_lv"], myo=(lab == CFG["lge_myo"]) | (lab == CFG["lge_scar"]),
                scar=lab == CFG["lge_scar"], rv=lab == CFG["lge_rv"])

EXCLUDED = []
for j in list(LGE):
    mk_ = masks(LGE[j]["lab"])
    b_ = 100.0 * mk_["scar"].sum() / max(1, mk_["myo"].sum())
    if b_ >= CFG["exclude_burden_ge"]:
        EXCLUDED.append(dict(lge=LGE[j]["name"], scar_burden_pct=round(b_, 1)))
        del LGE[j]
print(f"excluded by the pre-declared rule (scar >= {CFG['exclude_burden_ge']:.0f}% of myocardium = label error): "
      f"{EXCLUDED if EXCLUDED else 'none'} -> {len(LGE)} LGE patients used")
pd.DataFrame(EXCLUDED).to_csv(OUT / "tables" / "excluded_cases.csv", index=False)

# scar-quality / centre metadata
def lge_meta_row(j):
    return meta_lookup(sax_sheet(LGE_META), lge_files[j][0], lambda c: "path" not in c.lower() and c != "_xlsx")
SCARQ = {}
for j in LGE:
    m = lge_meta_row(j)
    q = next((v for k, v in m.items() if "scar" in k.lower() and "qual" in k.lower()), None)
    SCARQ[j] = q
CENTER = {}
for j in LGE:
    m = lge_meta_row(j)
    CENTER[j] = next((v for k, v in m.items() if re.search(r"(center|centre|vendor|site|hospital|manufacturer)", k.lower())), None)
print("Scar_Quality available for", sum(v is not None for v in SCARQ.values()), "patients;",
      "centre/vendor available for", sum(v is not None for v in CENTER.values()))

# %%
# ===================== Cell 5 · CINE motion extraction (Farneback) -> polar akinesia profiles =====================
def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))

def infer_layout(a):
    """For 3D cine stacks (H,W,Z*T): decide frame/slice interleaving. Returns (Z, T, layout)."""
    N = a.shape[2]
    if CFG["cine_T"]:
        T = int(CFG["cine_T"]); return N // T, T, CFG["cine_layout"] or "zmajor"
    small = [cv2.resize(a[..., k], (64, 64)) for k in range(N)]
    c1 = np.array([ncc(small[k], small[k + 1]) for k in range(N - 1)])
    best = None
    for T in range(8, min(60, N) + 1):
        if N % T:
            continue
        bnd = np.array([(k % T) == T - 1 for k in range(N - 1)])
        if bnd.sum() == 0 or (~bnd).sum() == 0:
            continue
        score = c1[~bnd].mean() - c1[bnd].mean()
        if best is None or score > best[0]:
            best = (score, T)
    if best is None or best[0] < 0.02:
        raise RuntimeError("Cannot infer cine layout; set CFG['cine_T'] and CFG['cine_layout'].")
    T = best[1]
    return N // T, T, "zmajor"

def load_cine(i):
    pi, pa = cine_files[i]
    a, zooms, aff = load_nii(pi)
    lab = load_nii(pa)[0] if pa is not None else None
    if a.ndim == 3:
        Z, T, lay = infer_layout(a)
        idx = (lambda z, t: z * T + t) if lay == "zmajor" else (lambda z, t: t * Z + z)
        a = np.stack([np.stack([a[..., idx(z, t)] for t in range(T)], -1) for z in range(Z)], 2)
        if lab is not None and lab.ndim == 3:
            lab = np.stack([np.stack([lab[..., idx(z, t)] for t in range(T)], -1) for z in range(Z)], 2)
    if lab is not None and lab.ndim == 3:   # annotated at a single phase only
        lab = np.repeat(lab[..., None], 1, -1)
    return a, (lab.astype(np.int16) if lab is not None else None), zooms, aff

def polar_coords(rr, cc, center, ref_world, frame):
    c0, c1, n = frame
    w = (rr - center[0])[:, None] * c0[None] + (cc - center[1])[:, None] * c1[None]
    e1 = ref_world - np.dot(ref_world, n) * n
    e1 /= (np.linalg.norm(e1) + 1e-9)
    e2 = np.cross(n, e1)
    return np.mod(np.arctan2(w @ e2, w @ e1), 2 * np.pi), np.hypot(rr - center[0], cc - center[1])

def to_world(vec_rc, frame):
    c0, c1, _ = frame
    return vec_rc[0] * c0 + vec_rc[1] * c1

def circ_smooth(p, sigma=1.0):
    return ndi.gaussian_filter1d(p, sigma, axis=-1, mode="wrap")

def seg_wall(L, ref_world, frame, nb):
    """Per angular bin: wall thickness (mm) and endocardial radius (mm) from a cine label slice."""
    myo, lv = L == CFG["cine_myo"], L == CFG["cine_lv"]
    if myo.sum() < 30:
        return None
    cy, cx = ndi.center_of_mass(lv if lv.sum() > 10 else ndi.binary_fill_holes(myo))
    rr, cc = np.nonzero(myo)
    th, rad = polar_coords(rr, cc, (cy, cx), ref_world, frame)
    b = np.clip((th / (2 * np.pi) * nb).astype(int), 0, nb - 1)
    thick, rin = np.full(nb, np.nan), np.full(nb, np.nan)
    for k in range(nb):
        r = rad[b == k]
        if len(r) >= 3:
            lo, hi = np.percentile(r, [5, 95])
            thick[k], rin[k] = (hi - lo + 1) * CFG["spacing"], lo * CFG["spacing"]
    return thick, rin

def fill_circ(p):
    """Fill NaNs by circular linear interpolation, then smooth."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return np.full_like(p, np.nan)
    if ok.sum() < len(p):
        x = np.arange(len(p)); xo = x[ok]
        p = np.interp(x, np.r_[xo - len(p), xo, xo + len(p)], np.r_[p[ok], p[ok], p[ok]])
    return circ_smooth(p)

def motion_profile(i):
    """Per-slice angular profiles of peak inward radial displacement and wall thickening (mm)."""
    f = OUT / "cache" / f"cine_{VER}_{fid(cine_files[i][0])}.npz"
    if f.exists():
        return dict(np.load(f, allow_pickle=True))
    a, lab, zooms, aff = load_cine(i)
    if lab is None:
        return None
    X, Y, Z, T = a.shape
    frame = plane_frame(aff)
    lvv = np.array([(lab[..., t] == CFG["cine_lv"]).sum() for t in range(lab.shape[-1])])
    labeled = np.where([(lab[..., t] > 0).sum() > 0 for t in range(lab.shape[-1])])[0]
    if len(labeled) == 0:
        return None
    ed = labeled[np.argmax(lvv[labeled])] if lab.shape[-1] == T else 0
    es = labeled[np.argmin(lvv[labeled])] if (lab.shape[-1] == T and len(labeled) > 1) else None
    edlab = lab[..., ed if lab.shape[-1] == T else 0]
    eslab = lab[..., es] if es is not None else None
    a = norm_intensity(a)
    nb, W = CFG["n_bins"], CFG["flow_win"]
    bins = np.linspace(0, 2 * np.pi, nb + 1)
    D, TH, POS, RVW, ZS, SD, STH = [], [], [], [], [], [], []
    pos_all = slice_positions(aff, Z)
    # pre-pass: patient-level RV direction (world) for slices whose RV label is missing
    rv_dirs = []
    for z in range(Z):
        L = resample2d(edlab[..., z].astype(np.float32), zooms, 0).astype(np.int16)
        lv, rv = L == CFG["cine_lv"], L == CFG["cine_rv"]
        if lv.sum() > 10 and rv.sum() > 10:
            v = np.array(ndi.center_of_mass(rv)) - np.array(ndi.center_of_mass(lv))
            w_ = to_world(v, frame); rv_dirs.append(w_ / (np.linalg.norm(w_) + 1e-9))
    rv_med = np.median(np.stack(rv_dirs), 0) if rv_dirs else frame[0]
    for z in range(Z):
        L = resample2d(edlab[..., z].astype(np.float32), zooms, 0).astype(np.int16)
        myo, lv, rv = L == CFG["cine_myo"], L == CFG["cine_lv"], L == CFG["cine_rv"]
        if myo.sum() < 30:
            continue
        cy, cx = ndi.center_of_mass(lv if lv.sum() > 10 else ndi.binary_fill_holes(myo))
        y0, x0 = int(max(0, cy - W)), int(max(0, cx - W))
        frames = [resample2d(a[..., z, t], zooms, 1) for t in range(T)]
        sl = (slice(y0, y0 + 2 * W), slice(x0, x0 + 2 * W))
        fr8 = [(np.clip(fr[sl], 0, 1) * 255).astype(np.uint8) for fr in frames]
        m = myo[sl]; lvc = lv[sl]
        rr, cc = np.nonzero(m)
        if len(rr) < 30 or fr8[0].shape != m.shape:
            continue
        ctr = (cy - y0, cx - x0)
        if rv.sum() > 10:
            ry, rx = ndi.center_of_mass(rv)
            ref = to_world(np.array([ry - cy, rx - cx]), frame)
        else:
            ref = None
        RVW.append(ref)
        theta, rad = polar_coords(rr, cc, ctr, ref if ref is not None else rv_med, frame)
        b = np.clip(np.digitize(theta, bins) - 1, 0, nb - 1)
        d_lv = ndi.distance_transform_edt(~lvc) if lvc.any() else np.ones_like(m, float)
        d_out = ndi.distance_transform_edt(m | lvc)
        depth = d_lv[rr, cc] / (d_lv[rr, cc] + d_out[rr, cc] + 1e-6)
        endo = depth < 0.5
        ur = np.stack([rr - ctr[0], cc - ctr[1]], 1).astype(np.float32)
        ur /= (np.linalg.norm(ur, axis=1, keepdims=True) + 1e-6)
        dt_ = np.zeros((T, nb)); tt_ = np.zeros((T, nb))
        for t in range(T):
            if t == ed:
                continue
            flow = cv2.calcOpticalFlowFarneback(fr8[ed], fr8[t], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            u = np.stack([flow[rr, cc, 1], flow[rr, cc, 0]], 1)        # (row, col) displacement
            u = u - np.median(u, 0, keepdims=True)                      # remove bulk translation
            inward = -(u * ur).sum(1) * CFG["spacing"]                  # mm
            for k in range(nb):
                s = b == k
                if s.sum() >= 2:
                    dt_[t, k] = inward[s].mean()
                    if (s & endo).sum() and (s & ~endo).sum():
                        tt_[t, k] = inward[s & endo].mean() - inward[s & ~endo].mean()
        if es is not None:
            dprof, tprof = dt_[es], tt_[es]
        else:
            dprof, tprof = np.percentile(dt_, 90, 0), np.percentile(tt_, 90, 0)
        # segmentation-based: wall thickening and endocardial inward motion ED->ES per angular bin, same angular reference
        refw = ref if ref is not None else rv_med
        sd_, sth_ = np.full(nb, np.nan), np.full(nb, np.nan)
        if eslab is not None:
            Les = resample2d(eslab[..., z].astype(np.float32), zooms, 0).astype(np.int16)
            ped, pes = seg_wall(L, refw, frame, nb), seg_wall(Les, refw, frame, nb)
            if ped is not None and pes is not None:
                (th_ed, rin_ed), (th_es, rin_es) = ped, pes
                sth_ = (th_es - th_ed) / (th_ed + 1e-6)                  # fractional systolic wall thickening
                sd_ = (rin_ed - rin_es) / (rin_ed + 1e-6)                # fractional endocardial inward motion
        SD.append(fill_circ(sd_)); STH.append(fill_circ(sth_))
        D.append(circ_smooth(dprof)); TH.append(circ_smooth(tprof)); POS.append(pos_all[z]); ZS.append(z)
    if len(D) < 2:
        return None
    out = dict(D=np.array(D), TH=np.array(TH), SD=np.array(SD), STH=np.array(STH), pos=np.array(POS), z=np.array(ZS), rv_world=rv_med,
               has_rv=np.array([r is not None for r in RVW]), ed=ed, es=-1 if es is None else es, T=T, Z=Z,
               name=cine_files[i][0].name)
    np.savez_compressed(f, **out)
    return out

def _norm_motion(D, TH):
    """1 - (motion relative to this patient's own typical motion), clipped to [0,1]."""
    D = np.nan_to_num(D, nan=np.nanmedian(D) if np.isfinite(D).any() else 0.0)
    TH = np.nan_to_num(TH, nan=np.nanmedian(TH) if np.isfinite(TH).any() else 0.0)
    rd = np.median(D[D > 0]) if (D > 0).any() else 1.0
    rt = np.median(TH[TH > 0]) if (TH > 0).sum() > 10 else None
    m = D / (rd + 1e-6) if rt is None else 0.5 * D / (rd + 1e-6) + 0.5 * TH / (rt + 1e-6)
    return ndi.gaussian_filter(np.clip(1.0 - m, 0, 1), (0.7, 1.0), mode=("nearest", "wrap"))

def has_seg(mp):
    return "STH" in mp and np.isfinite(mp["STH"]).mean() > 0.5

def anomaly_profile(mp, source=None):
    """Prior in [0,1] per (slice, angle). Thinning mode: mp holds precomputed A_sector / A_level / A_abs.
    Motion mode: patient-normalised akinesia score.
    source: 'seg'  = systolic wall thickening + endocardial excursion from cine ED/ES segmentations (primary, pre-registered)
            'flow' = Farneback optical-flow displacement/thickening (ablation)
            'combo'= mean of both."""
    if CFG["prior_source"] == "thinning":
        return mp["A_" + (source or CFG["thin_variant"])]
    source = source or CFG["motion_source"]
    if source in ("seg", "combo") and not has_seg(mp):
        source = "flow"                                    # no ES segmentation for this patient
    if source == "flow":
        return _norm_motion(mp["D"], mp["TH"])
    seg = _norm_motion(mp["SD"], mp["STH"])
    return seg if source == "seg" else 0.5 * (seg + _norm_motion(mp["D"], mp["TH"]))

t0 = time.time()
MOTION = {}
for j, i in (PAIR.items() if CFG["prior_source"] == "motion" else []):
    try:
        mp = motion_profile(i)
    except Exception as e:
        print(f"  cine {cine_files[i][0].name}: motion failed ({e})"); mp = None
    if mp is not None:
        MOTION[j] = mp
print(f"motion profiles for {len(MOTION)}/{len(PAIR)} paired patients in {time.time()-t0:.0f}s")
if MOTION:
    ex = next(iter(MOTION.values()))
    print(f"example: cine Z={int(ex['Z'])} T={int(ex['T'])} ED={int(ex['ed'])} ES={int(ex['es'])} (ES=-1 -> p90 over cycle); "
          f"slices with motion={len(ex['D'])}, RV seen on {int(ex['has_rv'].sum())}")
    n_seg = sum(has_seg(m_) for m_ in MOTION.values())
    print(f"segmentation-based wall motion available for {n_seg}/{len(MOTION)} patients "
          f"(needs cine labels at both ED and ES); motion_source = {CFG['motion_source']!r}")
    if n_seg < 0.8 * len(MOTION) and CFG["motion_source"] != "flow":
        print("  WARNING: ES segmentations missing for many patients; those fall back to optical flow.")


# ---------------- cine-derived NORMATIVE wall-thickness prior (no patient pairing needed) ----------------
def wall_thickness_slice(myo, lv, rv, frame, nb, ref_fb):
    """Per angular sector (0 = direction of the RV): wall thickness in mm (5-95 % radial extent of myocardium)."""
    if myo.sum() < 30:
        return None
    lvm = lv if (lv is not None and lv.sum() > 10) else (ndi.binary_fill_holes(myo) & ~myo)
    if lvm.sum() < 5:
        return None                                       # apical cap without cavity: thickness undefined
    cy, cx = ndi.center_of_mass(lvm)
    if rv is not None and rv.sum() > 10:
        ry, rx = ndi.center_of_mass(rv)
        ref = to_world(np.array([ry - cy, rx - cx]), frame)
    else:
        ref = ref_fb
    rr, cc = np.nonzero(myo)
    th, rad = polar_coords(rr, cc, (cy, cx), ref, frame)
    b = np.clip((th / (2 * np.pi) * nb).astype(int), 0, nb - 1)
    thick = np.full(nb, np.nan)
    for k in range(nb):
        r = rad[b == k]
        if len(r) >= 3:
            lo, hi = np.percentile(r, [5, 95])
            thick[k] = (hi - lo + 1) * CFG["spacing"]
    return thick

def rv_fallback(myo3, lv3, rv3, frame):
    dirs = []
    for k in range(len(myo3)):
        if lv3 is not None and rv3 is not None and lv3[k].sum() > 10 and rv3[k].sum() > 10:
            v = np.array(ndi.center_of_mass(rv3[k])) - np.array(ndi.center_of_mass(lv3[k]))
            w_ = to_world(v, frame); dirs.append(w_ / (np.linalg.norm(w_) + 1e-9))
    return np.median(np.stack(dirs), 0) if dirs else frame[0]

def thickness_rows(myo3, lv3, rv3, aff):
    """Stack (Z,H,W) -> slice positions and per-sector thickness rows for slices with a measurable wall."""
    frame = plane_frame(aff); nb = CFG["thin_bins"]
    pos_all = slice_positions(aff, len(myo3))
    ref_fb = rv_fallback(myo3, lv3, rv3, frame)
    K, TH = [], []
    for k in range(len(myo3)):
        t_ = wall_thickness_slice(myo3[k], None if lv3 is None else lv3[k], None if rv3 is None else rv3[k], frame, nb, ref_fb)
        if t_ is not None and np.isfinite(t_).mean() > 0.5:
            K.append(k); TH.append(fill_circ(t_))
    if len(K) < 2:
        return None
    K = np.array(K)
    has_myo = np.where(myo3.reshape(len(myo3), -1).any(1))[0]
    pm = pos_all[has_myo]
    zr = (pos_all[K] - pm.min()) / (pm.max() - pm.min() + 1e-6)      # base->apex position on the SAME scale paint_profile uses
    return K, pos_all[K], np.stack(TH), ref_fb, zr

def cine_norm_rows(i):
    """Labelled cine case -> (relative slice position, relative thickness rows) at end-diastole. Cached."""
    pa = cine_files[i][1]
    if pa is None:
        return None
    f = OUT / "cache" / f"cinenorm_{VER}_{fid(cine_files[i][0])}.npz"
    if f.exists():
        z = np.load(f); return (z["zr"], z["rel"]) if z["ok"] else None
    im = nib.load(str(pa)); lab = np.round(np.asarray(im.dataobj)).astype(np.int16)
    if lab.ndim == 4:
        lvv = (lab == CFG["cine_lv"]).reshape(-1, lab.shape[-1]).sum(0)
        lab = lab[..., int(np.argmax(lvv))]               # ED = largest LV cavity
    zooms = tuple(float(v) for v in im.header.get_zooms()[:3])
    rs = lambda a: np.stack([resample2d(a[..., z].astype(np.float32), zooms, 0) > 0.5 for z in range(a.shape[2])])
    out = thickness_rows(rs(lab == CFG["cine_myo"]), rs(lab == CFG["cine_lv"]), rs(lab == CFG["cine_rv"]), im.affine)
    if out is None or len(out[0]) < 3:
        np.savez_compressed(f, ok=False, zr=np.zeros(1), rel=np.zeros(1)); return None
    _, pos, TH, _, zr = out
    rel = TH / np.nanmedian(TH)
    np.savez_compressed(f, ok=True, zr=zr, rel=rel)
    return zr, rel

def zrel(pos):
    return (pos - pos.min()) / (pos.max() - pos.min() + 1e-6) if len(pos) > 1 else np.zeros_like(pos)

def interp_levels(table, zr):
    """table (L, ...) defined at level centres -> values at relative positions zr (linear, clamped)."""
    L = table.shape[0]; cen = (np.arange(L) + 0.5) / L
    zr = np.clip(zr, cen[0], cen[-1])
    hi = np.clip(np.searchsorted(cen, zr), 1, L - 1); lo = hi - 1
    w = ((zr - cen[lo]) / (cen[hi] - cen[lo] + 1e-9)).reshape((-1,) + (1,) * (table.ndim - 1))
    return (1 - w) * table[lo] + w * table[hi]

def thin_profile(myo3, lv3, rv3, aff):
    """LGE stack -> thinning priors per (slice, sector): A_sector (vs cine norm per level & sector, primary),
    A_level (vs cine norm per level only), A_abs (fixed mm threshold, no cine)."""
    out = thickness_rows(myo3, lv3, rv3, aff)
    if out is None:
        return None
    K, pos, TH, ref_fb, zr = out
    rel = TH / np.nanmedian(TH)
    z_s = (rel - interp_levels(NORM["mu_s"], zr)) / interp_levels(NORM["sd_s"], zr)
    z_l = (rel - interp_levels(NORM["mu_l"], zr)[:, None]) / interp_levels(NORM["sd_l"], zr)[:, None]
    sm = lambda a: ndi.gaussian_filter(np.clip(a, 0, 1), (0.5, 1.0), mode=("nearest", "wrap"))
    lo_, hi_ = CFG["thin_abs_lo"], CFG["thin_abs_hi"]
    return dict(A_sector=sm(-z_s / 3.0), A_level=sm(-z_l / 3.0), A_abs=sm((hi_ - TH) / (hi_ - lo_)),
                pos=pos, zr=zr, rv_world=ref_fb, thick=TH, rel=rel, zsec=z_s)

if CFG["prior_source"] == "thinning":
    t0 = time.time()
    dc_ = sax_sheet(CINE_META)
    rows_, lvef_ = {}, {}
    for i, (p, a) in enumerate(cine_files):
        if a is None:
            continue
        r_ = cine_norm_rows(i)
        if r_ is not None:
            rows_[i] = r_
            v = meta_lookup(dc_, p, lambda c: c.strip().lower() == "lvef")
            lvef_[i] = pd.to_numeric(next(iter(v.values()), np.nan), errors="coerce") if v else np.nan
    keep = [i for i in rows_ if np.isfinite(lvef_.get(i, np.nan)) and lvef_[i] >= CFG["norm_lvef_min"]]
    norm_desc = f"LVEF >= {CFG['norm_lvef_min']:.0f}%"
    if len(keep) < 20:
        keep, norm_desc = list(rows_), "all labelled cine (too few with LVEF metadata)"
    Lv, nb_ = CFG["thin_levels"], CFG["thin_bins"]
    per_level = [[] for _ in range(Lv)]
    for i in keep:
        zr_, rel_ = rows_[i]
        for zz, rr_ in zip(zr_, rel_):
            per_level[min(Lv - 1, int(zz * Lv))].append(rr_)
    mu_s, sd_s, mu_l, sd_l = np.ones((Lv, nb_)), np.full((Lv, nb_), 0.25), np.ones(Lv), np.full(Lv, 0.25)
    for l_ in range(Lv):
        if len(per_level[l_]) >= 10:
            R = np.stack(per_level[l_])
            m_ = np.nanmedian(R, 0); mu_s[l_] = circ_smooth(m_)
            sd_s[l_] = np.maximum(circ_smooth(1.4826 * np.nanmedian(np.abs(R - m_), 0)), 0.05)
            mu_l[l_] = np.nanmedian(R); sd_l[l_] = max(1.4826 * np.nanmedian(np.abs(R - mu_l[l_])), 0.05)
    NORM = dict(mu_s=mu_s, sd_s=sd_s, mu_l=mu_l, sd_l=sd_l, n_patients=len(keep), cohort=norm_desc,
                n_rows=[len(x) for x in per_level])
    np.savez(OUT / "tables" / "normative_wall_thickness.npz", **{k: v for k, v in NORM.items() if k != "cohort"})
    print(f"cine normative wall-thickness reference: {len(keep)} patients ({norm_desc}); slices per level "
          f"(base->apex) = {NORM['n_rows']}; built in {time.time()-t0:.0f}s")
    print(f"  normative relative thickness per level (median over sectors): {np.round(np.median(mu_s, 1), 2).tolist()}; "
          f"robust SD: {np.round(np.median(sd_s, 1), 2).tolist()}")
    MOTION = {}                                            # name kept: per-LGE-patient prior profiles
    for j in LGE:
        mk = masks(LGE[j]["lab"])
        tp = thin_profile(mk["myo"], mk["lv"], mk["rv"], LGE[j]["aff"])
        if tp is not None:
            MOTION[j] = tp
    print(f"thinning priors for {len(MOTION)}/{len(LGE)} LGE patients (from LGE anatomy labels; scar labels NOT used)")
    THIN_TABLE = pd.DataFrame([dict(lge=LGE[j]["name"], mean_thickness_mm=float(np.nanmean(mp_["thick"])),
                                    min_sector_z=float(np.nanmin(mp_["zsec"]))) for j, mp_ in MOTION.items()])
    THIN_TABLE.to_csv(OUT / "tables" / "lge_thinning_summary.csv", index=False)

# %%
# ===================== Cell 6 · transfer to LGE grid + GATE B (pseudo-label quality) =====================
if not NOPRIOR:
    def zrel(pos):
        return (pos - pos.min()) / (pos.max() - pos.min() + 1e-6) if len(pos) > 1 else np.zeros_like(pos)

    def paint_profile(lab_or_myo, A, prof_z, aff, rv_world_fallback, center_override=None, use_lge_rv=True,
                      mirror=None, zflip=None):
        """Paint an angular anomaly profile A[k_slice, bin] onto LGE slices.
        lab_or_myo: (Z,H,W) uint8 labels (training: GT anatomy) or bool myo (test-time: predicted myo).
        prof_z: relative slice positions of profile rows. Returns (Z,H,W) float32 and per-slice validity."""
        mirror = CFG["angle_mirror"] if mirror is None else mirror
        zflip = CFG["z_flip"] if zflip is None else zflip
        if zflip:
            prof_z = 1.0 - np.asarray(prof_z)
        frame = plane_frame(aff)
        is_lab = lab_or_myo.dtype == np.uint8
        Zl = lab_or_myo.shape[0]
        pos = slice_positions(aff, Zl)
        if is_lab:
            myo_all = (lab_or_myo == CFG["lge_myo"]) | (lab_or_myo == CFG["lge_scar"])
        else:
            myo_all = lab_or_myo.astype(bool)
        has = np.where(myo_all.reshape(Zl, -1).any(1))[0]
        out = np.zeros(lab_or_myo.shape, np.float32)
        valid = np.zeros(Zl, bool)
        if len(has) == 0:
            return out, valid
        zr = np.full(Zl, np.nan)
        zr[has] = zrel(pos[has])
        order = np.argsort(prof_z)
        pz, PA = prof_z[order], A[order]
        nb = A.shape[1]
        for k in has:
            myo = myo_all[k]
            if is_lab and use_lge_rv:
                lv = lab_or_myo[k] == CFG["lge_lv"]; rv = lab_or_myo[k] == CFG["lge_rv"]
            else:
                lv = ndi.binary_fill_holes(myo) & ~myo; rv = np.zeros_like(myo)
            cy, cx = ndi.center_of_mass(lv if lv.sum() > 10 else ndi.binary_fill_holes(myo))
            if rv.sum() > 10:
                ry, rx = ndi.center_of_mass(rv)
                ref = to_world(np.array([ry - cy, rx - cx]), frame)
            else:
                ref = rv_world_fallback
            rr, cc = np.nonzero(myo)
            th, _ = polar_coords(rr, cc, (cy, cx), ref, frame)
            if mirror:
                th = np.mod(2 * np.pi - th, 2 * np.pi)
            # interpolate profile along z
            zk = np.clip(zr[k], pz[0], pz[-1])
            hi = np.searchsorted(pz, zk); hi = np.clip(hi, 1, len(pz) - 1); lo = hi - 1
            wz = (zk - pz[lo]) / (pz[hi] - pz[lo] + 1e-9)
            row = (1 - wz) * PA[lo] + wz * PA[hi]
            fb = th / (2 * np.pi) * nb - 0.5
            b0 = np.floor(fb).astype(int); wb = fb - b0
            val = (1 - wb) * row[b0 % nb] + wb * row[(b0 + 1) % nb]
            out[k][rr, cc] = val
            valid[k] = zr[k] >= pz[0] - 0.15 and zr[k] <= pz[-1] + 0.15
        return out, valid

    def soften(a):
        return 1 / (1 + np.exp(-(a - CFG["pl_center"]) / CFG["pl_temp"]))

    def build_pl(j, source_j=None, source=None, mirror=None, zflip=None):
        mp = MOTION[source_j if source_j is not None else j]
        A = anomaly_profile(mp, source)
        raw, valid = paint_profile(LGE[j]["lab"], A, mp["zr"] if "zr" in mp else zrel(mp["pos"]), LGE[j]["aff"], mp["rv_world"],
                                   mirror=mirror, zflip=zflip)
        myo = masks(LGE[j]["lab"])["myo"]
        return (soften(raw) * myo).astype(np.float32), raw, valid

    PAIRED = sorted(MOTION)
    rng = np.random.RandomState(0)
    perm = list(PAIRED)
    while len(perm) > 1 and any(a == b for a, b in zip(perm, PAIRED)):
        rng.shuffle(perm)
    SHUF_SRC = dict(zip(PAIRED, perm))
    PL, PL_RAW, PL_VALID, PL_SHUF = {}, {}, {}, {}
    for j in PAIRED:
        PL[j], PL_RAW[j], PL_VALID[j] = build_pl(j)
        PL_SHUF[j] = build_pl(j, SHUF_SRC[j])[0]

    from sklearn.metrics import roc_auc_score, roc_curve
    def pl_quality(plmap, valid=None):
        """Pooled pixel AUROC, median per-patient AUROC, Dice@0.5 (scar-positive patients) and patient-level
        Spearman rho between mean pseudo-label in myocardium and GT scar burden (alignment-insensitive)."""
        valid = valid or PL_VALID
        ys, ss, dices, paucs, mean_pl, burden = [], [], [], [], [], []
        for j in PAIRED:
            mk = masks(LGE[j]["lab"])
            v = valid[j][:, None, None] & mk["myo"]
            y_, s_ = mk["scar"][v], plmap[j][v]
            ys.append(y_); ss.append(s_)
            if 0 < y_.mean() < 1:
                paucs.append(roc_auc_score(y_, s_))
            g = mk["scar"] & v
            if g.sum():
                pred = (plmap[j] > 0.5) & v
                dices.append(2 * (pred & g).sum() / (pred.sum() + g.sum() + 1e-9))
            if v.sum():
                mean_pl.append(float(s_.mean())); burden.append(float(y_.mean()))
        y, s = np.concatenate(ys), np.concatenate(ss)
        auc = roc_auc_score(y, s) if 0 < y.mean() < 1 else np.nan
        rho = stats.spearmanr(mean_pl, burden)[0] if len(burden) > 4 else np.nan
        return dict(pixel_AUROC=auc, median_patient_AUROC=float(np.median(paucs)) if paucs else np.nan,
                    dice_thr05=float(np.mean(dices)) if dices else np.nan, patient_burden_rho=rho), (y, s)

    rows = []
    THIN = CFG["prior_source"] == "thinning"
    PRIMARY = CFG["thin_variant"] if THIN else CFG["motion_source"]
    SOURCES = ["sector", "level", "abs"] if THIN else ["seg", "flow", "combo"]
    for src in SOURCES:
        if not THIN and src != "flow" and not any(has_seg(MOTION[j]) for j in PAIRED):
            continue
        own = {j: build_pl(j, source=src)[0] for j in PAIRED} if src != PRIMARY else PL
        shf = {j: build_pl(j, SHUF_SRC[j], source=src)[0] for j in PAIRED} if src != PRIMARY else PL_SHUF
        q_own, _ = pl_quality(own); q_shf, _ = pl_quality(shf)
        rows.append(dict(source=src, cine="own patient", **q_own)); rows.append(dict(source=src, cine="shuffled patient", **q_shf))
        if THIN and src == "abs":
            PL_ABS = own
    # geometry-convention diagnostics on the primary source (reported, never auto-selected)
    for nm, mi, zf in [("angles mirrored", True, False), ("base/apex flipped", False, True), ("both", True, True)]:
        alt = {j: build_pl(j, mirror=(mi != CFG["angle_mirror"]), zflip=(zf != CFG["z_flip"]))[0] for j in PAIRED}
        q_alt, _ = pl_quality(alt)
        rows.append(dict(source=PRIMARY, cine=(f"sanity: own, {nm} (expected lower)" if THIN else f"own, {nm}"), **q_alt))
    if not THIN or "PL_ABS" not in globals():
        PL_ABS = PL
    gateB = pd.DataFrame(rows).rename(columns={"cine": "prior from"} if THIN else {})
    print(gateB.round(3).to_string(index=False))
    gateB.to_csv(OUT / "tables" / "gateB_pseudolabel_quality.csv", index=False)
    qB, roc_real = pl_quality(PL); qS, roc_shuf = pl_quality(PL_SHUF)
    auc_real, auc_shuf = qB["pixel_AUROC"], qS["pixel_AUROC"]
    coverage = np.mean([PL_VALID[j][masks(LGE[j]["lab"])["myo"].reshape(len(PL_VALID[j]), -1).any(1)].mean() for j in PAIRED])
    print(f"slice coverage of pseudo-labels (myo slices with valid cine match): {coverage*100:.1f}%")
    GATE_B_PASS = bool(auc_real > 0.6 and auc_real - auc_shuf > 0.05)
    print(f"\nGATE B ({PRIMARY}): own {auc_real:.3f} vs shuffled {auc_shuf:.3f}, "
          f"patient-level burden rho {qB['patient_burden_rho']:.2f} -> {'PASS' if GATE_B_PASS else 'FAIL'}")
    if not GATE_B_PASS and THIN:
        print("Thinning prior does not separate scar from healthy myocardium on this data (e.g. mostly acute / non-transmural\n"
              "scar, which is not thinned). Compare the 'abs' row: if that is also ≈ 0.5, wall thinning carries no scar signal here.")
    elif not GATE_B_PASS:
        print("How to read the table:\n"
              "  * own ≈ shuffled AND burden rho ≈ 0  -> cine and LGE are probably not the same patients (check Gate A table)\n"
              "    or the motion signal carries no scar information on this data.\n"
              "  * burden rho clearly > 0 but pixel AUROC ≈ 0.5 -> right patients, wrong spatial alignment;\n"
              "    look at the 'mirrored' / 'flipped' rows (a large jump there means a geometry-convention problem).")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for (y, s), lbl in [(roc_real, f"own patient (AUROC {auc_real:.2f})"), (roc_shuf, f"other patient's prior (AUROC {auc_shuf:.2f})")]:
        if 0 < y.mean() < 1:
            fpr, tpr, _ = roc_curve(y, s); ax[0].plot(fpr, tpr, label=f"{lbl}")
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
    ax[0].set_title(f"{'Thinning' if THIN else 'Motion'} pseudo-label ({PRIMARY}) vs GT scar"); ax[0].legend()
    y, s = roc_real
    ax[1].hist(s[y == 0], bins=40, alpha=0.6, density=True, label="healthy myocardium")
    ax[1].hist(s[y == 1], bins=40, alpha=0.6, density=True, label="scar")
    ax[1].set_xlabel("soft pseudo-label"); ax[1].legend(); ax[1].set_title("Pseudo-label distribution")
    savefig("fig_gateB_pseudolabel_roc")
    if not GATE_B_PASS and not CFG["continue_if_gate_b_fails"]:
        raise RuntimeError("GATE B FAILED (stopped on purpose, not a bug) — stopping before the GPU grid so no time is wasted. Send the two tables above "
                           "(Gate A verification + Gate B). To run anyway set CFG['continue_if_gate_b_fails']=True.")
else:
    # LGE-only study: no pseudo-label prior; empty containers keep the shared training code unchanged
    PL, PL_SHUF, PL_ABS, PL_VALID, PAIRED, SHUF_SRC = {}, {}, {}, {}, [], {}
    auc_real = auc_shuf = float("nan"); GATE_B_PASS = True
    print("LGE-only study: no pseudo-label prior, Gate B not applicable.")

# %%
# ===================== Cell 7 · EDA (dataset paper-table numbers + sanity plots) =====================
rows = []
for j, d in LGE.items():
    mk = masks(d["lab"])
    sp = CFG["spacing"] ** 2 * d["zsp"] / 1000
    rows.append(dict(j=j, name=d["name"], n_slices=len(d["img"]), myo_slices=int(mk["myo"].reshape(len(d["img"]), -1).any(1).sum()),
                     scar_ml=mk["scar"].sum() * sp, myo_ml=mk["myo"].sum() * sp,
                     burden_pct=100 * mk["scar"].sum() / max(1, mk["myo"].sum()), paired=j in MOTION,
                     scar_quality=SCARQ.get(j), center=CENTER.get(j)))
EDA = pd.DataFrame(rows)
EDA.to_csv(OUT / "tables" / "eda_lge.csv", index=False)
print(EDA.describe(include="all").T[["count", "mean", "std", "min", "max"]].to_string())
print(f"scar-positive patients: {(EDA.scar_ml>0).sum()}/{len(EDA)}; paired: {EDA.paired.sum()}")

fig, ax = plt.subplots(2, 3, figsize=(13, 7))
ax[0, 0].hist(EDA.n_slices, bins=15); ax[0, 0].set_title("LGE SAX slices / patient")
ax[0, 1].hist(EDA.burden_pct, bins=15); ax[0, 1].set_title("GT scar burden (% of myocardium)")
ax[0, 2].hist(EDA.scar_ml, bins=15); ax[0, 2].set_title("GT scar volume (mL)")
cents = []
for d in LGE.values():
    m = masks(d["lab"])["myo"]
    for k in range(len(m)):
        if m[k].any():
            cents.append(ndi.center_of_mass(m[k]))
cents = np.array(cents)
C = CFG["crop"]
ax[1, 0].scatter(cents[:, 1], cents[:, 0], s=3, alpha=0.4); ax[1, 0].set_xlim(0, C); ax[1, 0].set_ylim(C, 0)
ax[1, 0].set_title("Myocardium centroid after centre crop (must be inside)")
vals = np.concatenate([d["img"][masks(d["lab"])["myo"]].astype(np.float32) for d in LGE.values()])
sc = np.concatenate([d["img"][masks(d["lab"])["scar"]].astype(np.float32) for d in LGE.values()])
ax[1, 1].hist(vals, bins=50, alpha=0.6, density=True, label="myocardium"); ax[1, 1].hist(sc, bins=50, alpha=0.6, density=True, label="scar")
ax[1, 1].legend(); ax[1, 1].set_title("LGE intensity (normalised)")
if EDA.scar_quality.notna().any():
    EDA.groupby("scar_quality").burden_pct.mean().plot.bar(ax=ax[1, 2]); ax[1, 2].set_title("burden by Scar_Quality")
else:
    ax[1, 2].axis("off")
savefig("fig_eda")
edge = ((cents < 10) | (cents > C - 10)).any(1).mean()
if edge > 0.02:
    print(f"WARNING: {edge*100:.1f}% of myocardium centroids are near the crop edge; increase CFG['crop'] or spacing.")

# motion-pipeline demonstration figure
if PAIRED and CFG["prior_source"] == "thinning":
    # normative reference (cine) + one LGE patient: thickness z-scores -> prior -> GT
    jdemo = max(PAIRED, key=lambda j: masks(LGE[j]["lab"])["scar"].sum())
    mp = MOTION[jdemo]
    kz = int(np.argmax(masks(LGE[jdemo]["lab"])["scar"].reshape(len(LGE[jdemo]["lab"]), -1).sum(1)))
    fig, ax = plt.subplots(1, 5, figsize=(22, 3.9))
    im = ax[0].imshow(NORM["mu_s"], aspect="auto", cmap="viridis"); plt.colorbar(im, ax=ax[0])
    ax[0].set_title(f"cine normative rel. thickness\n(n={NORM['n_patients']}, {NORM['cohort']})", fontsize=9)
    ax[0].set_xlabel("sector (0 = RV direction)"); ax[0].set_ylabel("level (base -> apex)")
    im = ax[1].imshow(mp["zsec"], aspect="auto", cmap="RdBu", vmin=-4, vmax=4); plt.colorbar(im, ax=ax[1])
    ax[1].set_title("this patient: thickness z-score vs norm", fontsize=9); ax[1].set_xlabel("sector"); ax[1].set_ylabel("LGE slice")
    im = ax[2].imshow(anomaly_profile(mp), aspect="auto", cmap="magma", vmin=0, vmax=1); plt.colorbar(im, ax=ax[2])
    ax[2].set_title("thinning prior (slice x sector)", fontsize=9)
    ax[3].imshow(LGE[jdemo]["img"][kz].astype(np.float32), cmap="gray")
    ax[3].imshow(np.ma.masked_equal(PL[jdemo][kz], 0), cmap="jet", alpha=0.5, vmin=0, vmax=1); ax[3].set_title("soft pseudo-label on LGE")
    ax[4].imshow(LGE[jdemo]["img"][kz].astype(np.float32), cmap="gray")
    ax[4].contour(masks(LGE[jdemo]["lab"])["scar"][kz], colors="r", linewidths=1)
    ax[4].contour(masks(LGE[jdemo]["lab"])["myo"][kz], colors="y", linewidths=0.6); ax[4].set_title("GT scar (red) / myo (yellow)")
    for x in ax[3:]:
        x.axis("off")
    savefig("fig_prior_pipeline")
elif PAIRED:
    jdemo = max(PAIRED, key=lambda j: masks(LGE[j]["lab"])["scar"].sum())
    mp = MOTION[jdemo]; i = PAIR[jdemo]
    a, lab, zooms, aff = load_cine(i)
    zmid = int(mp["z"][len(mp["z"]) // 2]); ed = int(mp["ed"]); es = int(mp["es"]) if int(mp["es"]) >= 0 else a.shape[3] // 3
    an = norm_intensity(a)
    f_ed, f_es = resample2d(an[..., zmid, ed], zooms, 1), resample2d(an[..., zmid, es], zooms, 1)
    flow = cv2.calcOpticalFlowFarneback((f_ed * 255).astype(np.uint8), (f_es * 255).astype(np.uint8), None, 0.5, 3, 15, 3, 5, 1.2, 0)
    kz = np.argmax(masks(LGE[jdemo]["lab"])["scar"].reshape(len(LGE[jdemo]["lab"]), -1).sum(1))
    fig, ax = plt.subplots(1, 6, figsize=(21, 3.8))
    ax[0].imshow(f_ed, cmap="gray"); ax[0].set_title("cine ED")
    ax[1].imshow(f_es, cmap="gray"); ax[1].set_title("cine ES")
    ax[2].imshow(np.hypot(flow[..., 0], flow[..., 1]), cmap="magma"); ax[2].set_title("|flow| ED→ES (px)")
    im = ax[3].imshow(anomaly_profile(mp), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax[3].set_title("akinesia profile (slice × angle)"); ax[3].set_xlabel("angle bin from RV"); plt.colorbar(im, ax=ax[3])
    ax[4].imshow(LGE[jdemo]["img"][kz].astype(np.float32), cmap="gray"); ax[4].imshow(np.ma.masked_equal(PL[jdemo][kz], 0), cmap="jet", alpha=0.5, vmin=0, vmax=1)
    ax[4].set_title("pseudo-label on LGE")
    ax[5].imshow(LGE[jdemo]["img"][kz].astype(np.float32), cmap="gray"); ax[5].contour(masks(LGE[jdemo]["lab"])["scar"][kz], colors="r", linewidths=1)
    ax[5].contour(masks(LGE[jdemo]["lab"])["myo"][kz], colors="y", linewidths=0.6); ax[5].set_title("GT scar (red) / myo (yellow)")
    for x in ax[[0, 1, 2, 4, 5]]:
        x.axis("off")
    savefig("fig_motion_pipeline")

# %%
# ===================== Cell 8 · folds, validation set, nested label subsets =====================
ALL = sorted(LGE)
scar_pos = {j: bool(masks(LGE[j]["lab"])["scar"].any()) for j in ALL}

def make_folds(seed=42):
    r = np.random.RandomState(seed)
    pos = [j for j in ALL if scar_pos[j]]; neg = [j for j in ALL if not scar_pos[j]]
    r.shuffle(pos); r.shuffle(neg)
    folds = [[] for _ in range(CFG["folds"])]
    for k, j in enumerate(pos + neg):
        folds[k % CFG["folds"]].append(j)
    return folds

FOLDS = make_folds()
def split(fold, seed):
    test = FOLDS[fold]
    rest = [j for j in ALL if j not in test]
    r = np.random.RandomState(1000 + fold + seed)
    rp = [j for j in rest if scar_pos[j]]; r.shuffle(rp)
    rn = [j for j in rest if not scar_pos[j]]; r.shuffle(rn)
    val = rp[:CFG["n_val"]]          # scar-positive only: an empty prediction must score 0, not 0.25 as in v1
    pool = [j for j in rest if j not in val]
    r2 = np.random.RandomState(2000 + fold + seed)
    order = list(pool); r2.shuffle(order)
    firstpos = next((k for k, j in enumerate(order) if scar_pos[j]), 0)
    order.insert(0, order.pop(firstpos))                 # every subset contains >=1 scar-positive patient
    return test, val, order

def labeled_subset(order, frac):
    return order[:max(1, int(math.ceil(frac * len(order))))]    # nested by construction

sp_rows = []
for f in range(CFG["folds"]):
    te, va, order = split(f, CFG["seeds"][0])
    for fr in CFG["label_fracs"]:
        L = labeled_subset(order, fr)
        sp_rows.append(dict(fold=f, frac=fr, n_test=len(te), n_val=len(va), n_pool=len(order), n_labeled=len(L),
                            n_unlabeled=len(order) - len(L), n_unlabeled_with_motion=sum(j in MOTION for j in order if j not in L)))
SPLITS = pd.DataFrame(sp_rows); SPLITS.to_csv(OUT / "tables" / "splits.csv", index=False)
print(SPLITS.to_string(index=False))

# %%
# ===================== Cell 9 · model, losses, GPU augmentation =====================
def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class UNet2Head(nn.Module):
    """Shared encoder-decoder; heads: myocardium logit + myo SDF (anatomy) and scar logit (pathology)."""
    def __init__(self, in_ch=1, w=32, depth=5):
        super().__init__()
        ch = [w * 2 ** k for k in range(depth)]
        self.enc = nn.ModuleList([conv_block(in_ch if k == 0 else ch[k - 1], ch[k]) for k in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[k], ch[k - 1], 2, stride=2) for k in range(depth - 1, 0, -1)])
        self.dec = nn.ModuleList([conv_block(2 * ch[k - 1], ch[k - 1]) for k in range(depth - 1, 0, -1)])
        self.anat = nn.Sequential(conv_block(w, w), nn.Conv2d(w, 2, 1))
        self.path = nn.Sequential(conv_block(w, w), nn.Conv2d(w, 1, 1))
    def forward(self, x):
        skips = []
        for k, e in enumerate(self.enc):
            x = e(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = up(x); x = dec(torch.cat([x, skips.pop()], 1))
        a = self.anat(x)
        return dict(myo=a[:, 0:1], sdf=torch.tanh(a[:, 1:2]), scar=self.path(x))

def soft_dice_loss(logit, target, mask=None, eps=1.0):
    p = torch.sigmoid(logit)
    if mask is not None:
        p, target = p * mask, target * mask
    inter = (p * target).sum((1, 2, 3)); den = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (den + eps)).mean()

def sdf_target(myo_np):
    """Normalised signed distance of myocardium (negative inside), per slice, tanh-squashed."""
    out = np.zeros(myo_np.shape, np.float32)
    for k in range(len(myo_np)):
        m = myo_np[k]
        if m.any():
            d = ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)
            out[k] = np.tanh(d / 8.0)
        else:
            out[k] = 1.0
    return out

def rand_affine(B, device):
    # random multiple of 90 deg + small jitter: with the random flip this covers all 8 in-plane orientations,
    # so the model does not depend on how a scanner/dataset orients short-axis images (needed for EMIDEC/MyoPS)
    ang = torch.randint(0, 4, (B,), device=device).float() * (math.pi / 2) + (torch.rand(B, device=device) * 2 - 1) * math.radians(20)
    sc = 1 + (torch.rand(B, device=device) * 2 - 1) * 0.15
    tx, ty = [(torch.rand(B, device=device) * 2 - 1) * 0.08 for _ in range(2)]
    flip = torch.where(torch.rand(B, device=device) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    th = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    return th

def warp(x, th, mode):
    g = F.affine_grid(th, x.shape, align_corners=False)
    return F.grid_sample(x, g, mode=mode, padding_mode="zeros", align_corners=False)

def intensity_aug(x):
    B = x.shape[0]
    g = torch.exp((torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * 0.4)
    x = x.clamp(0, 1) ** g
    x = x * (1 + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * 0.15) + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * 0.05
    return x + torch.randn_like(x) * 0.02

def norm_in(x):
    return (x - 0.5) / 0.25

# ---------------- heart-ROI cascade: localiser -> centred crop -> scar model -> paste back ----------------
def gt_center(d):
    m = masks(d["lab"])["myo"]
    if not m.any():
        return (d["img"].shape[1] // 2, d["img"].shape[2] // 2)
    _, yy, xx = np.nonzero(m)
    return (int(round(yy.mean())), int(round(xx.mean())))

def _roi_box(c, S, H, W):
    y0, x0 = int(c[0]) - S // 2, int(c[1]) - S // 2
    return y0, x0, max(0, y0), max(0, x0), min(H, y0 + S), min(W, x0 + S)

def crop_roi(a, c, S):
    Z, H, W = a.shape
    out = np.zeros((Z, S, S), a.dtype)
    y0, x0, ys, xs, ye, xe = _roi_box(c, S, H, W)
    if ye > ys and xe > xs:
        out[:, ys - y0:ye - y0, xs - x0:xe - x0] = a[:, ys:ye, xs:xe]
    return out

def paste_roi(r, c, shape):
    Z, H, W = shape; S = r.shape[1]
    out = np.zeros(shape, r.dtype)
    y0, x0, ys, xs, ye, xe = _roi_box(c, S, H, W)
    if ye > ys and xe > xs:
        out[:, ys:ye, xs:xe] = r[:, ys - y0:ye - y0, xs - x0:xe - x0]
    return out

def roi_input(d, c, S):
    """Heart-centred crop, intensity re-normalised INSIDE the crop (so tightly cropped external images match)."""
    img = crop_roi(d["img"].astype(np.float32), c, S)
    valid = crop_roi(np.ones(d["img"].shape, np.uint8), c, S).astype(bool)
    v = img[valid]
    if v.size > 100:
        lo, hi = np.percentile(v, [0.5, 99.5])
        img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    img[~valid] = 0
    return img.astype(np.float32)

def fov_mask(n, S, device, p):
    """Random tight field of view around the centre (simulates pre-cropped datasets such as EMIDEC)."""
    m = torch.ones(n, 1, S, S, device=device)
    for i in range(n):
        if random.random() < p:
            h = int(S * random.uniform(0.3, 0.5)); cy = S // 2 + random.randint(-S // 10, S // 10)
            cx = S // 2 + random.randint(-S // 10, S // 10)
            m[i] = 0; m[i, :, max(0, cy - h):cy + h, max(0, cx - h):cx + h] = 1
    return m

LOC_DIR = RUNS / "localizers"; LOC_DIR.mkdir(exist_ok=True)
def loc_input(img3):
    x = torch.from_numpy(np.asarray(img3, np.float32)).to(DEV).unsqueeze(1)
    return F.avg_pool2d(x, CFG["loc_down"])

def train_localizer(fold):
    """Myocardium localiser for one CV fold, trained only on that fold's non-test patients (anatomy labels)."""
    path = LOC_DIR / f"loc_fold{fold}.pt"
    model = UNet2Head(1, CFG["loc_width"]).to(DEV)
    if path.exists():
        return load_ckpt(model, path)
    seed_all(100 + fold)
    test, val, order = split(fold, CFG["seeds"][0])
    js = [j for j in order + val if j in LGE]
    X = torch.cat([loc_input(LGE[j]["img"]) for j in js]).half()
    Y = torch.cat([F.max_pool2d(torch.from_numpy(masks(LGE[j]["lab"])["myo"].astype(np.float32)).to(DEV).unsqueeze(1),
                                CFG["loc_down"]) for j in js]).half()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    try:
        loc_scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    except (AttributeError, TypeError):
        loc_scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
    for it in range(CFG["loc_iters"]):
        model.train()
        idx = torch.randint(0, len(X), (CFG["batch"],), device=DEV)
        th = rand_affine(len(idx), DEV)
        x = intensity_aug(warp(X[idx].float(), th, "bilinear")); y = (warp(Y[idx].float(), th, "nearest") > 0.5).float()
        # tight-FOV augmentation centred on the heart (labels follow the mask)
        for i in range(len(idx)):
            if random.random() < 0.5 and y[i].sum() > 0:
                yy, xx = torch.nonzero(y[i, 0], as_tuple=True)
                cy, cx = int(yy.float().mean()), int(xx.float().mean()); S_ = x.shape[-1]
                h = int(S_ * random.uniform(0.2, 0.45)); mk = torch.zeros_like(x[i])
                mk[:, max(0, cy - h):cy + h, max(0, cx - h):cx + h] = 1
                x[i] = x[i] * mk; y[i] = y[i] * mk
        with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
            o = model(norm_in(x))
            loss = F.binary_cross_entropy_with_logits(o["myo"].float(), y) + soft_dice_loss(o["myo"].float(), y)
        opt.zero_grad(set_to_none=True); loc_scaler.scale(loss).backward(); loc_scaler.step(opt); loc_scaler.update()
    save_ckpt(model, path)
    return model

LOC_VER = 2     # v2: valid-region mask, flip TTA, probability-mass component choice, plausibility fallback

@torch.no_grad()
def locate(models, img3, valid=None, zsp=8.0, return_info=False):
    """Heart centre (row, col) on the full grid from the localiser ensemble. Uses NO labels.
    1) average the ensemble (+ horizontal-flip TTA); 2) ignore zero padding outside the real image;
    3) pick the 3-D myocardium component with the largest probability mass; 4) if it is implausible
    (myocardial volume outside 10-500 mL, or hugging the image border), try the next components, then fall back
    to the centre of the real image region."""
    x = norm_in(loc_input(img3))
    p = 0
    for m_ in models:
        m_.eval()
        with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
            p = p + torch.sigmoid(m_(x)["myo"].float())
            p = p + torch.flip(torch.sigmoid(m_(torch.flip(x, [3]))["myo"].float()), [3])
    p = F.interpolate(p / (2 * len(models)), size=img3.shape[1:], mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
    H, W = img3.shape[1:]
    if valid is None:
        valid = np.ones((H, W), bool)
    core = ndi.binary_erosion(valid, iterations=4) if valid.sum() > 400 else valid
    p = p * core[None]
    vy, vx = np.nonzero(valid)
    vcen = (int(round(vy.mean())), int(round(vx.mean()))) if len(vy) else (H // 2, W // 2)
    info = dict(fallback="none")
    m = p > 0.5
    if m.sum() < 20:
        m = p > max(0.1, float(np.percentile(p[:, core], 99.8))) if core.any() else p > 0.1
    lab_, n_ = ndi.label(m)
    c_out = None
    if n_ > 0:
        mass = ndi.sum(p, lab_, range(1, n_ + 1))
        border = ndi.binary_dilation(~core, iterations=3)
        for rank, k in enumerate(np.argsort(-mass)[:5] + 1):          # largest probability mass first
            comp = lab_ == k
            vol_ml = comp.sum() * CFG["spacing"] ** 2 * zsp / 1000.0
            _, yy, xx = np.nonzero(comp)
            touches = border[yy, xx].mean() > 0.2
            if 10 <= vol_ml <= 500 and not touches:
                c_out = (int(round(yy.mean())), int(round(xx.mean())))
                if rank > 0:
                    info["fallback"] = f"used component #{rank + 1} (largest was implausible)"
                break
            if rank == 0:
                info["fallback"] = f"implausible component ({vol_ml:.0f} mL{', at border' if touches else ''})"
    else:
        info["fallback"] = "no component"
    if c_out is None:                           # CMR is planned around the heart: centre of the real image region
        c_out = vcen; info["fallback"] += " -> image centre"
    return (c_out, p, info) if return_info else (c_out, p)

def predict_roi(models, d, c, tta=None, size=None):
    """Scar/myo probabilities on the full grid from a heart-centred ROI (ensemble-averaged if several models)."""
    img = roi_input(d, c, size or CFG["roi"])
    outs = [predict_img(m_, img, tta=tta) for m_ in (models if isinstance(models, (list, tuple)) else [models])]
    ps = np.mean([o[0] for o in outs], 0); pm = np.mean([o[1] for o in outs], 0)
    return paste_roi(ps, c, d["img"].shape), paste_roi(pm, c, d["img"].shape)

# %%
# ===================== Cell 10 · data tensors + trainer =====================
METHODS = {
    "unet":            dict(motion=0, mt=0, sdf=False, input_motion=False, pl="real", hard=False, conf=True),
    "mt":              dict(motion=0, mt=1, sdf=False, input_motion=False, pl="real", hard=False, conf=True),
    "unet_sdf":        dict(motion=0, mt=0, sdf=True,  input_motion=False, pl="real", hard=False, conf=True),
    "mt_sdf":          dict(motion=0, mt=1, sdf=True,  input_motion=False, pl="real", hard=False, conf=True),
    "moscar":          dict(motion=1, mt=0, sdf=True,  input_motion=False, pl="real", hard=False, conf=True),
    "moscar_mt":       dict(motion=1, mt=1, sdf=True,  input_motion=False, pl="real", hard=False, conf=True),
    "moscar_nosdf":    dict(motion=1, mt=0, sdf=False, input_motion=False, pl="real", hard=False, conf=True),
    "moscar_hard":     dict(motion=1, mt=0, sdf=True,  input_motion=False, pl="real", hard=True,  conf=True),
    "moscar_noconf":   dict(motion=1, mt=0, sdf=True,  input_motion=False, pl="real", hard=False, conf=False),
    "moscar_shuffled": dict(motion=1, mt=0, sdf=True,  input_motion=False, pl="shuffled", hard=False, conf=True),
    "moscar_absthr":   dict(motion=1, mt=0, sdf=True,  input_motion=False, pl="abs",      hard=False, conf=True),
    "mti_input":       dict(motion=0, mt=0, sdf=False, input_motion=True,  pl="real", hard=False, conf=True),
    # cascade ablation: identical UNet, but a fixed field of view around the image centre (no localiser, no GT centre)
    "unet_nocrop":     dict(motion=0, mt=0, sdf=False, input_motion=False, pl="real", hard=False, conf=True, nocrop=True),
}

def img_center(d):
    """Label-free centre of the real (non-padded) image region — used by the no-cascade ablation."""
    v = d.get("valid")
    if v is None or not np.any(v):
        return (d["img"].shape[1] // 2, d["img"].shape[2] // 2)
    yy, xx = np.nonzero(v)
    return (int(round(yy.mean())), int(round(xx.mean())))

def fov_size(M):
    return CFG["nocrop_size"] if M.get("nocrop") else CFG["roi"]

def patient_tensors(js, plsrc="real", input_motion_maps=None, nocrop=False):
    """Stack slices that contain myocardium for training (all slices kept for val/test elsewhere)."""
    X, MY, SC, SD, PLm, HASPL, MOT, PID = [], [], [], [], [], [], [], []
    S_ = (CFG["nocrop_size"] if nocrop else CFG["roi"]) + 2 * CFG["roi_margin"]
    for j in js:
        c_ = img_center(LGE[j]) if nocrop else gt_center(LGE[j])
        d = dict(img=roi_input(LGE[j], c_, S_), lab=crop_roi(LGE[j]["lab"], c_, S_)); mk = masks(d["lab"])
        keep = np.where(mk["myo"].reshape(len(d["img"]), -1).any(1))[0]
        if len(keep) == 0:
            continue
        sdf = sdf_target(mk["myo"][keep])
        if j in MOTION:
            src = {"real": PL, "shuffled": PL_SHUF, "abs": PL_ABS}[plsrc]
            pl = crop_roi(src[j], c_, S_)[keep]; hp = PL_VALID[j][keep]
        else:
            pl = np.zeros((len(keep),) + d["img"].shape[1:], np.float32); hp = np.zeros(len(keep), bool)
        X.append(d["img"][keep].astype(np.float32)); MY.append(mk["myo"][keep]); SC.append(mk["scar"][keep])
        SD.append(sdf); PLm.append(pl); HASPL.append(hp); PID += [j] * len(keep)
        if input_motion_maps is not None:
            MOT.append(input_motion_maps[j][keep])
    if not X:
        return None
    T_ = lambda a, dt=torch.float16: torch.from_numpy(np.concatenate(a)).to(DEV, dt).unsqueeze(1)
    out = dict(x=T_(X), myo=T_(MY), scar=T_(SC), sdf=T_(SD), pl=T_(PLm),
               haspl=torch.from_numpy(np.concatenate(HASPL)).to(DEV), pid=np.array(PID))
    if input_motion_maps is not None:
        out["mot"] = T_(MOT)
    return out

def mti_maps_train(js):
    """Motion input channel for training patients: anomaly painted on (slightly dilated) GT myocardium."""
    maps = {}
    for j in js:
        if j in MOTION:
            m = ndi.binary_dilation(masks(LGE[j]["lab"])["myo"], iterations=2, structure=np.ones((1, 3, 3)))
            maps[j] = (ndi.maximum_filter(PL[j], size=(1, 5, 5)) * m).astype(np.float32)
        else:
            maps[j] = np.zeros(LGE[j]["img"].shape, np.float32)
    return maps

def mti_maps_test(js, myo_pred):
    """Test-time motion channel: painted on *predicted* myocardium (no GT anatomy); RV direction from cine."""
    maps = {}
    for j in js:
        if CFG["prior_source"] == "thinning":
            tp = thin_profile(myo_pred[j].astype(bool), None, None, LGE[j]["aff"])
            if tp is None:
                maps[j] = np.zeros(LGE[j]["img"].shape, np.float32); continue
            raw, _ = paint_profile(myo_pred[j].astype(bool), anomaly_profile(tp), tp["zr"], LGE[j]["aff"], tp["rv_world"],
                                   use_lge_rv=False)
            m = ndi.binary_dilation(myo_pred[j], iterations=2, structure=np.ones((1, 3, 3)))
            maps[j] = ndi.maximum_filter(soften(raw) * myo_pred[j], size=(1, 5, 5)) * m
        elif j in MOTION:
            mp = MOTION[j]
            raw, _ = paint_profile(myo_pred[j], anomaly_profile(mp), zrel(mp["pos"]), LGE[j]["aff"], mp["rv_world"],
                                   use_lge_rv=False)
            m = ndi.binary_dilation(myo_pred[j], iterations=2, structure=np.ones((1, 3, 3)))
            maps[j] = ndi.maximum_filter(soften(raw) * myo_pred[j], size=(1, 5, 5)) * m
        else:
            maps[j] = np.zeros(LGE[j]["img"].shape, np.float32)
    return maps

def predict_patient(model, j, mot=None, tta=None):
    return predict_img(model, LGE[j]["img"], mot, tta)

@torch.no_grad()
def predict_img(model, img, mot=None, tta=None):
    tta = CFG["tta"] if tta is None else tta
    model.eval()
    x = torch.from_numpy(img.astype(np.float32)).to(DEV).unsqueeze(1)
    if mot is not None:
        x_in = torch.cat([norm_in(x), torch.from_numpy(mot.astype(np.float32)).to(DEV).unsqueeze(1)], 1)
    else:
        x_in = norm_in(x)
    ps, pm = [], []
    for k in range(0, len(x_in), 32):
        xb = x_in[k:k + 32]
        with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
            o = model(xb)
            s, m = torch.sigmoid(o["scar"]).float(), torch.sigmoid(o["myo"]).float()
            if tta:
                o2 = model(torch.flip(xb, [3]))
                s = 0.5 * (s + torch.flip(torch.sigmoid(o2["scar"]).float(), [3]))
                m = 0.5 * (m + torch.flip(torch.sigmoid(o2["myo"]).float(), [3]))
        ps.append(s[:, 0].cpu().numpy()); pm.append(m[:, 0].cpu().numpy())
    return np.concatenate(ps), np.concatenate(pm)

def postprocess(ps, pm, thr=0.5):
    myo = pm > 0.5
    scar = (ps > thr) & myo                 # scar is anatomically inside myocardium (same rule for every method)
    return scar, myo | scar

def val_score(model, js, mot_maps=None, nocrop=False):
    """Mean hard Dice over scar-positive validation patients (+ tiny soft-Dice tie-breaker so that all-empty
    predictions are not a flat plateau). Scar-free patients are not used: an empty prediction would score 1.0 there."""
    hard, soft = [], []
    for j in js:
        g = masks(LGE[j]["lab"])["scar"]
        if not g.any():
            continue
        R_ = CFG["nocrop_size"] if nocrop else CFG["roi"]
        c_ = img_center(LGE[j]) if nocrop else gt_center(LGE[j])
        ps, pm = predict_img(model, roi_input(LGE[j], c_, R_), tta=False)
        g = crop_roi(g, c_, R_)
        sc, _ = postprocess(ps, pm)
        hard.append(2 * (sc & g).sum() / (sc.sum() + g.sum() + 1e-9))
        p = ps * (pm > 0.5)
        soft.append(2 * (p * g).sum() / (p.sum() + g.sum() + 1e-9))
    return float(np.mean(hard) + 1e-3 * np.mean(soft)) if hard else 0.0

def save_ckpt(model, path):
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}, path)

def load_ckpt(model, path):
    sd = torch.load(path, map_location=DEV)
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    return model

def train_run(method, frac, fold, seed):
    tag = f"{method}_f{int(frac*100):03d}_fold{fold}_s{seed}"
    rdir = RUNS / tag
    if (rdir / "done.json").exists():
        return tag
    rdir.mkdir(exist_ok=True)
    seed_all(seed)
    M = METHODS[method]
    test, val, order = split(fold, seed)
    Lset = labeled_subset(order, frac); Uset = [j for j in order if j not in Lset]
    in_ch = 2 if M["input_motion"] else 1
    mot_tr = mti_maps_train(order + val) if M["input_motion"] else None
    mot_val = mot_tr
    NC = bool(M.get("nocrop")); R = fov_size(M)
    Ld = patient_tensors(Lset, M["pl"], mot_tr, nocrop=NC)
    # setting (same for every method): scar labels only for Lset; myocardium contours for all training patients
    # (state this in the paper — myo/SDF losses use the "unlabelled" patients' myocardium, scar losses do not)
    Ud = patient_tensors(Uset, M["pl"], mot_tr, nocrop=NC) if Uset else None
    model = UNet2Head(in_ch, CFG["width"]).to(DEV).to(memory_format=torch.channels_last)
    teacher = None
    if M["mt"]:
        teacher = UNet2Head(in_ch, CFG["width"]).to(DEV); teacher.load_state_dict(model.state_dict())
        for p in teacher.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG["lr"], total_steps=CFG["iters"], pct_start=0.05,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
    bl = CFG["batch"] // 2 if Ud is not None else CFG["batch"]
    bu = CFG["batch"] - bl if Ud is not None else 0
    hist = dict(it=[], loss=[], l_sup=[], l_mot=[], l_mt=[], val_dice=[])
    best, bad, t0 = -1, 0, time.time()
    run_l = defaultdict(float); n_l = 0

    scar_idx = torch.nonzero(Ld["scar"].flatten(1).amax(1) > 0).flatten()

    def batch(dct, n, oversample=0.0):
        idx = torch.randint(0, len(dct["x"]), (n,), device=DEV)
        k = int(round(oversample * n))
        if k and len(scar_idx):
            idx[:k] = scar_idx[torch.randint(0, len(scar_idx), (k,), device=DEV)]
        b = {k: v[idx].float() for k, v in dct.items() if k not in ("pid", "haspl")}
        b["haspl"] = dct["haspl"][idx]
        return b

    for it in range(1, CFG["iters"] + 1):
        model.train()
        bL = batch(Ld, bl, CFG["scar_oversample"])
        parts = [bL] + ([batch(Ud, bu)] if bu else [])
        B = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        nL = bl
        th = rand_affine(len(B["x"]), DEV)
        if M["input_motion"]:
            raise NotImplementedError("prior-as-input baselines are not supported in the ROI cascade")
        cs = slice(CFG["roi_margin"], CFG["roi_margin"] + R)                    # jittered heart-centred ROI (or fixed FOV)
        x = warp(B["x"], th, "bilinear")[..., cs, cs]
        myo = (warp(B["myo"], th, "nearest") > 0.5).float()[..., cs, cs]
        scar = (warp(B["scar"], th, "nearest") > 0.5).float()[..., cs, cs]
        sdf = (warp(B["sdf"] - 1, th, "bilinear") + 1)[..., cs, cs]
        pl = warp(B["pl"], th, "bilinear")[..., cs, cs]
        fm = fov_mask(len(x), R, DEV, CFG["fov_aug_p"])
        x, myo, scar, pl = x * fm, myo * fm, scar * fm, pl * fm
        x_geo = x                                                               # before intensity aug (for MT views)
        x = intensity_aug(x) * fm
        xin = norm_in(x)
        if M["input_motion"]:
            xin = torch.cat([xin, warp(B["mot"], th, "bilinear")], 1)
        ramp = min(1.0, it / (CFG["warmup_frac"] * CFG["iters"]))
        ramp = math.exp(-5 * (1 - ramp) ** 2)
        with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
            o = model(xin.contiguous(memory_format=torch.channels_last))
            l_myo = F.binary_cross_entropy_with_logits(o["myo"], myo) + soft_dice_loss(o["myo"], myo)
            l_sup = F.binary_cross_entropy_with_logits(o["scar"][:nL], scar[:nL]) + soft_dice_loss(o["scar"][:nL], scar[:nL])
            loss = l_sup + CFG["w_myo"] * l_myo
            if M["sdf"]:
                loss = loss + CFG["w_sdf"] * F.l1_loss(o["sdf"].float(), sdf)
            l_mot = torch.zeros((), device=DEV)
            if M["motion"] and bu:
                u = slice(nL, None)
                valid = B["haspl"][u].float().view(-1, 1, 1, 1) * myo[u]
                q = (pl[u] > 0.5).float() if M["hard"] else pl[u].clamp(0, 1)
                w = (2 * q - 1).abs() ** CFG["conf_gamma"] if M["conf"] else torch.ones_like(q)
                w = w * valid
                bce = F.binary_cross_entropy_with_logits(o["scar"][u].float(), q, reduction="none")
                # class-balanced: most myocardium moves normally, so an unbalanced loss mostly says "no scar"
                # (this drove v1 MoScar to empty predictions)
                pos_r = (q > 0.5).float()
                wp, wn = w * pos_r, w * (1 - pos_r)
                l_pos = (bce * wp).sum() / (wp.sum() + 1e-6)
                l_neg = (bce * wn).sum() / (wn.sum() + 1e-6)
                l_mot = 0.5 * l_pos + 0.5 * l_neg if wp.sum() > 0 else 0.5 * l_neg
                loss = loss + CFG["w_motion"] * ramp * l_mot
            l_mt = torch.zeros((), device=DEV)
            if M["mt"] and bu:
                u = slice(nL, None)
                with torch.no_grad():
                    teacher.train(False)
                    to = teacher((xin[u] + 0.0).contiguous())                    # weak view
                if CFG["mt_strong"]:                                            # strong view: 2x intensity aug + cutout
                    xs_ = intensity_aug(intensity_aug(x_geo[u])) * fm[u]
                    for i_ in range(len(xs_)):
                        hh = R // 5; yy0 = random.randint(0, R - hh); xx0 = random.randint(0, R - hh)
                        xs_[i_, :, yy0:yy0 + hh, xx0:xx0 + hh] = 0
                    st = torch.sigmoid(model(norm_in(xs_).contiguous())["scar"].float())
                else:
                    st = torch.sigmoid(model((xin[u] + torch.randn_like(xin[u]) * 0.1).contiguous())["scar"].float())
                l_mt = F.mse_loss(st * myo[u], torch.sigmoid(to["scar"].float()) * myo[u])
                loss = loss + CFG["w_mt"] * ramp * l_mt
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt); scaler.update(); sched.step()
        if teacher is not None:
            with torch.no_grad():
                for pt, ps_ in zip(teacher.parameters(), model.parameters()):
                    pt.mul_(CFG["ema"]).add_(ps_.detach(), alpha=1 - CFG["ema"])
                for bt, bs in zip(teacher.buffers(), model.buffers()):
                    bt.copy_(bs)
        run_l["loss"] += loss.item(); run_l["sup"] += l_sup.item(); run_l["mot"] += float(l_mot); run_l["mt"] += float(l_mt); n_l += 1
        if it % CFG["val_every"] == 0 or it == CFG["iters"]:
            vd = val_score(model, val, mot_val, nocrop=NC)
            hist["it"].append(it); hist["loss"].append(run_l["loss"] / n_l); hist["l_sup"].append(run_l["sup"] / n_l)
            hist["l_mot"].append(run_l["mot"] / n_l); hist["l_mt"].append(run_l["mt"] / n_l); hist["val_dice"].append(vd)
            run_l = defaultdict(float); n_l = 0
            if it < CFG["min_iter_frac"] * CFG["iters"]:
                continue                              # same burn-in for every method; no selection before it
            if vd > best:
                best, bad = vd, 0
                save_ckpt(model, rdir / "best.pt")
            else:
                bad += 1
            if bad >= CFG["patience"]:
                break
    json.dump(hist, open(rdir / "hist.json", "w"))
    load_ckpt(model, rdir / "best.pt")
    # ---- test-time prediction ----
    if M["input_motion"]:
        ref_tag = f"unet_f{int(frac*100):03d}_fold{fold}_s{seed}"
        ref = load_probs(ref_tag)
        if ref is None:
            raise RuntimeError(f"mti_input needs {ref_tag} first (for predicted test anatomy).")
        mot_te = mti_maps_test(test, {j: ref[j][1] for j in test})
    else:
        mot_te = None
    probs = {}
    for j in test:
        probs[j] = (predict_roi(model, LGE[j], img_center(LGE[j]), size=R) if NC
                    else predict_roi(model, LGE[j], CENTERS[(fold, j)]))
    save_probs(tag, probs)
    json.dump(dict(tag=tag, method=method, frac=frac, fold=fold, seed=seed, best_val=best, iters_run=it,
                   n_labeled=len(Lset), n_unlabeled=len(Uset), minutes=(time.time() - t0) / 60),
              open(rdir / "done.json", "w"))
    del model, teacher, Ld, Ud
    torch.cuda.empty_cache()
    return tag

def save_probs(tag, probs):
    np.savez_compressed(PROBS / f"{tag}.npz",
                        **{f"s_{j}": (p[0] * 255).astype(np.uint8) for j, p in probs.items()},
                        **{f"m_{j}": (p[1] > 0.5) for j, p in probs.items()})

def load_probs(tag):
    f = PROBS / f"{tag}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    js = sorted({int(k[2:]) for k in z.files if k.startswith("s_")})
    return {j: (z[f"s_{j}"].astype(np.float32) / 255.0, z[f"m_{j}"]) for j in js}

# %%
# ===================== Cell 11 · experiment grid (resumable; headline runs first) =====================
GRID = []
for seed in CFG["seeds"]:
    for fr in sorted(CFG["label_fracs"]):                       # 10% first: the headline regime
        for fold in range(CFG["folds"]):
            for m in CFG["curve_methods"]:
                GRID.append((m, fr, fold, seed))
    for fr in sorted(CFG["ablation_fracs"]):
        for fold in range(CFG["folds"]):
            for m in CFG["ablation_methods"]:
                GRID.append((m, fr, fold, seed))
    if seed in CFG["nocrop_seeds"]:                             # cascade ablation (one seed; it is a design check)
        for fr in sorted(CFG["nocrop_fracs"]):
            for fold in range(CFG["folds"]):
                for m in CFG["nocrop_methods"]:
                    GRID.append((m, fr, fold, seed))
GRID = list(dict.fromkeys(GRID))
if CFG["stage"] == "pilot":
    GRID = [(m, fr, fo, s) for s in CFG["seeds"] for fr in CFG["pilot_fracs"] for fo in CFG["pilot_folds"]
            if fo < CFG["folds"] for m in CFG["pilot_methods"]]
    print("STAGE = pilot: go/no-go runs only. If the pilot verdict (end of Cell 13) is GO, set CFG['stage']='full' and "
          "commit again — pilot runs are reused.")
# mti_input needs the matching unet run first
GRID.sort(key=lambda r: (0 if r[0] != "mti_input" else 1))
# ---- stage 1 of the cascade: one heart localiser per fold (shared by every method) + localisation quality ----
CENTERS, LOC_ROWS = {}, []
t_loc = time.time()
for fold in range(CFG["folds"]):
    loc = train_localizer(fold)
    for j in FOLDS[fold]:
        c_, _, inf_ = locate([loc], LGE[j]["img"], LGE[j]["valid"], LGE[j]["zsp"], return_info=True)
        CENTERS[(fold, j)] = c_
        g_ = gt_center(LGE[j]); myo_ = masks(LGE[j]["lab"])["myo"]
        inside = crop_roi(myo_.astype(np.uint8), c_, CFG["roi"]).sum() / max(1, myo_.sum())
        LOC_ROWS.append(dict(fold=fold, lge=LGE[j]["name"], centre_err_mm=float(np.hypot(c_[0] - g_[0], c_[1] - g_[1])) * CFG["spacing"],
                             roi_myo_coverage=float(inside), fallback=inf_["fallback"]))
LOCDF = pd.DataFrame(LOC_ROWS); LOCDF.to_csv(OUT / "tables" / "localisation_cv.csv", index=False)
print(f"heart localisation on CV test patients ({time.time()-t_loc:.0f}s): centre error median "
      f"{LOCDF.centre_err_mm.median():.1f} mm (max {LOCDF.centre_err_mm.max():.1f}); myocardium inside ROI: median "
      f"{LOCDF.roi_myo_coverage.median()*100:.1f}%, min {LOCDF.roi_myo_coverage.min()*100:.1f}%; "
      f"fallback used for {(LOCDF.fallback != 'none').sum()} patients")
if LOCDF.roi_myo_coverage.min() < 0.9:
    print("WARNING: some ROIs cut off >10% of the myocardium — inspect localisation_cv.csv")

done_before = sum((RUNS / f"{m}_f{int(fr*100):03d}_fold{fo}_s{s}" / "done.json").exists() for m, fr, fo, s in GRID)
print(f"grid: {len(GRID)} runs, {done_before} already done")
TIME_BUDGET_H = CFG["time_budget_h"] if ON_KAGGLE else 1e9          # stop cleanly before Kaggle's 12 h limit
t_start = time.time()
for k, (m, fr, fo, s) in enumerate(GRID):
    if (time.time() - t_start) / 3600 > TIME_BUDGET_H:
        print("time budget reached — re-run the notebook to continue (finished runs are skipped)."); break
    t1 = time.time()
    tag = train_run(m, fr, fo, s)
    dj = json.load(open(RUNS / tag / "done.json"))
    print(f"[{k+1}/{len(GRID)}] {tag:38s} val_dice={dj['best_val']:.3f} iters={dj['iters_run']} ({(time.time()-t1)/60:.1f} min)")

# %%
# ===================== Cell 12 · patient-level 3D evaluation =====================
def surf_dist(a, b, spacing):
    if a.sum() == 0 or b.sum() == 0:
        return np.nan, np.nan
    zz, yy, xx = np.nonzero(a | b)
    pad = 3
    sl = (slice(max(0, zz.min() - 1), zz.max() + 2), slice(max(0, yy.min() - pad), yy.max() + pad + 1),
          slice(max(0, xx.min() - pad), xx.max() + pad + 1))
    a, b = a[sl], b[sl]
    st = ndi.generate_binary_structure(3, 1)
    sa = a ^ ndi.binary_erosion(a, st); sb = b ^ ndi.binary_erosion(b, st)
    da = ndi.distance_transform_edt(~sb, sampling=spacing)[sa]
    db = ndi.distance_transform_edt(~sa, sampling=spacing)[sb]
    alld = np.concatenate([da, db])
    return float(max(np.percentile(da, 95), np.percentile(db, 95))), float(alld.mean())

def calib(p, y, nb=15):
    bins = np.linspace(0, 1, nb + 1); idx = np.clip(np.digitize(p, bins) - 1, 0, nb - 1)
    ece = 0.0; acc, conf, cnt = [], [], []
    for k in range(nb):
        s = idx == k
        if s.any():
            ece += s.mean() * abs(y[s].mean() - p[s].mean())
            acc.append(y[s].mean()); conf.append(p[s].mean()); cnt.append(s.sum())
        else:
            acc.append(np.nan); conf.append(np.nan); cnt.append(0)
    return float(ece), float(((p - y) ** 2).mean()), (np.array(conf), np.array(acc), np.array(cnt))

def patient_metrics(j, ps, pm):
    r = volume_metrics(LGE[j], ps, pm)
    r["j"] = j; r["scar_quality"] = SCARQ.get(j); r["center"] = CENTER.get(j)
    return r

def volume_metrics(d, ps, pm):
    mk = masks(d["lab"])
    g, gm = mk["scar"], mk["myo"]
    sc, my = postprocess(ps, pm)
    vox = CFG["spacing"] ** 2 * d["zsp"] / 1000.0
    spacing = (d["zsp"], CFG["spacing"], CFG["spacing"])
    r = dict(scar_pos=bool(g.any()))
    inter = (sc & g).sum()
    r["dice"] = 2 * inter / (sc.sum() + g.sum()) if g.any() else np.nan
    r["iou"] = inter / ((sc | g).sum()) if g.any() else np.nan
    r["precision"] = inter / sc.sum() if sc.sum() else (np.nan if not g.any() else 0.0)
    r["recall"] = inter / g.sum() if g.any() else np.nan
    r["hd95_mm"], r["assd_mm"] = surf_dist(sc, g, spacing)
    r["myo_dice"] = 2 * (my & gm).sum() / (my.sum() + gm.sum() + 1e-9)
    r["vol_gt_ml"], r["vol_pred_ml"] = g.sum() * vox, sc.sum() * vox
    r["vol_abs_err_ml"] = abs(r["vol_pred_ml"] - r["vol_gt_ml"])
    r["burden_gt_pct"] = 100 * g.sum() / max(1, gm.sum())
    r["burden_pred_pct"] = 100 * sc.sum() / max(1, my.sum())
    r["burden_abs_err_pp"] = abs(r["burden_pred_pct"] - r["burden_gt_pct"])
    r["burden_rel_err"] = abs(r["vol_pred_ml"] / r["vol_gt_ml"] - 1) if g.any() else np.nan
    roi = ndi.binary_dilation(gm, iterations=2, structure=np.ones((1, 3, 3)))
    r["ece"], r["brier"], _ = calib(ps[roi], g[roi].astype(float))
    gs, psl = g.reshape(len(g), -1).any(1), sc.reshape(len(sc), -1).any(1)
    r["slice_sens"] = (gs & psl).sum() / gs.sum() if gs.any() else np.nan
    r["slice_spec"] = (~gs & ~psl).sum() / (~gs).sum() if (~gs).any() else np.nan
    r["fp_vol_ml_on_negative"] = r["vol_pred_ml"] if not g.any() else np.nan
    return r

recs = []
for m, fr, fo, s in GRID:
    tag = f"{m}_f{int(fr*100):03d}_fold{fo}_s{s}"
    mf = RUNS / tag / "metrics.csv"
    if mf.exists():
        recs.append(pd.read_csv(mf)); continue
    pr = load_probs(tag)
    if pr is None:
        continue
    df = pd.DataFrame([patient_metrics(j, *pr[j]) for j in pr])
    df["method"], df["frac"], df["fold"], df["seed"] = m, fr, fo, s
    df.to_csv(mf, index=False); recs.append(df)

# motion-only reference (no network; pseudo-label thresholded on GT myocardium -> oracle anatomy, disclosed as such)
mo = []
for j in PAIRED:
    mk = masks(LGE[j]["lab"])
    r = patient_metrics(j, PL[j], mk["myo"].astype(np.float32))
    r.update(method="prior_only(oracle-myo)", frac=0.0, fold=-1, seed=-1); mo.append(r)
if mo:
    recs.append(pd.DataFrame(mo))
RES = pd.concat(recs, ignore_index=True) if recs else pd.DataFrame()
RES.to_csv(OUT / "tables" / "all_patient_metrics.csv", index=False)
print("patient-level rows:", len(RES))

# %%
# ===================== Cell 13 · statistics: bootstrap CIs, Wilcoxon + Holm, gap-widening test =====================
def boot_ci(x, n=None, f=np.mean, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    r = np.random.RandomState(seed); n = n or CFG["n_boot"]
    bs = [f(x[r.randint(0, len(x), len(x))]) for _ in range(n)]
    return float(f(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = ~(np.isnan(x) | np.isnan(y)); x, y = x[k], y[k]
    if len(x) < 3:
        return np.nan
    return 2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)

METRICS = ["dice", "iou", "hd95_mm", "assd_mm", "burden_abs_err_pp", "vol_abs_err_ml", "burden_rel_err", "ece", "brier",
           "myo_dice", "slice_sens", "slice_spec"]
summ = []
if len(RES):
    nets = RES[RES.fold >= 0]
    # average over seeds per patient first, so each patient counts once
    P = nets.groupby(["method", "frac", "j"]).mean(numeric_only=True).reset_index()
    for (m, fr), g in P.groupby(["method", "frac"]):
        row = dict(method=m, frac=fr, n_patients=len(g), n_scar_pos=int(g.scar_pos.sum()))
        for met in METRICS:
            mu, lo, hi = boot_ci(g[met])
            row[met] = mu; row[met + "_lo"] = lo; row[met + "_hi"] = hi
        row["burden_ccc"] = ccc(g.burden_pred_pct, g.burden_gt_pct)
        row["burden_pearson"] = stats.pearsonr(g.burden_pred_pct, g.burden_gt_pct)[0] if len(g) > 2 else np.nan
        summ.append(row)
SUMMARY = pd.DataFrame(summ).sort_values(["frac", "method"]) if summ else pd.DataFrame()
SUMMARY.to_csv(OUT / "tables" / "summary_ci.csv", index=False)
if len(SUMMARY):
    show = SUMMARY[["method", "frac", "n_patients", "dice", "dice_lo", "dice_hi", "hd95_mm", "assd_mm", "burden_abs_err_pp",
                    "burden_ccc", "ece", "myo_dice"]]
    print(show.round(3).to_string(index=False))

def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, k in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[k])); adj[k] = run
    return adj

TESTS = []
if len(RES):
    for fr in sorted(P.frac.unique()):
        A = P[(P.method == REF) & (P.frac == fr)].set_index("j")
        if not len(A):
            continue
        comps = []
        for b in sorted(P[P.frac == fr].method.unique()):
            if b == REF or b in CFG["nocrop_methods"]:
                continue
            Bm = P[(P.method == b) & (P.frac == fr)].set_index("j")
            js = A.index.intersection(Bm.index)
            js = [j for j in js if A.loc[j, "scar_pos"]]
            if len(js) < 5:
                continue
            d = A.loc[js, "dice"].values - Bm.loc[js, "dice"].values
            try:
                p = stats.wilcoxon(d, alternative="two-sided", zero_method="zsplit").pvalue
            except ValueError:
                p = 1.0
            mu, lo, hi = boot_ci(d)
            rb = (np.sum(d > 0) - np.sum(d < 0)) / len(d)        # matched-pairs rank-biserial (sign) effect size
            comps.append(dict(frac=fr, comparison=f"{REF} vs {b}", n=len(js), mean_diff_dice=mu, ci_lo=lo, ci_hi=hi,
                              wins=int((d > 0).sum()), losses=int((d < 0).sum()), effect_rb=rb, p_wilcoxon=p))
        if comps:
            adj = holm([c["p_wilcoxon"] for c in comps])
            for c, a in zip(comps, adj):
                c["p_holm"] = a
            TESTS += comps
TESTS = pd.DataFrame(TESTS)
TESTS.to_csv(OUT / "tables" / "paired_tests.csv", index=False)

# cascade ablation: UNet with localiser crop vs the same UNet on a fixed image-centre field of view,
# matched on seed(s) so the only difference is the cascade (Holm over the label budgets)
CASC = []
if len(RES):
    for nm_ in CFG["nocrop_methods"]:
        rows_ = []
        for fr in sorted(CFG["nocrop_fracs"]):
            sub = nets[(nets.frac == fr) & nets.seed.isin(CFG["nocrop_seeds"])]
            A = sub[sub.method == "unet"].groupby("j").mean(numeric_only=True)
            Bm = sub[sub.method == nm_].groupby("j").mean(numeric_only=True)
            js = [j for j in A.index.intersection(Bm.index) if A.loc[j, "scar_pos"]]
            if len(js) < 5:
                continue
            d = A.loc[js, "dice"].values - Bm.loc[js, "dice"].values
            try:
                p = stats.wilcoxon(d, zero_method="zsplit").pvalue
            except ValueError:
                p = 1.0
            mu, lo, hi = boot_ci(d)
            rows_.append(dict(frac=fr, comparison=f"unet vs {nm_}", n=len(js), mean_diff_dice=mu, ci_lo=lo, ci_hi=hi,
                              wins=int((d > 0).sum()), losses=int((d < 0).sum()), p_wilcoxon=p,
                              hd95_cascade=A.loc[js, "hd95_mm"].mean(), hd95_nocrop=Bm.loc[js, "hd95_mm"].mean()))
        if rows_:
            for r_, a_ in zip(rows_, holm([r_["p_wilcoxon"] for r_ in rows_])):
                r_["p_holm"] = a_
            CASC += rows_
CASC = pd.DataFrame(CASC)
CASC.to_csv(OUT / "tables" / "cascade_ablation.csv", index=False)
if len(CASC):
    print("\ncascade ablation (localiser crop vs fixed image-centre FOV, same UNet, matched seeds):")
    print(CASC.round(4).to_string(index=False))
if len(TESTS):
    print(TESTS.round(4).to_string(index=False))

# gap-widening: is (moscar - unet) larger at the smallest label fraction than at 100 %?  (paired bootstrap over patients)
GAP = []
if len(RES):
    for fr in sorted(P.frac.unique()):
        a = P[(P.method == REF) & (P.frac == fr)].set_index("j"); b = P[(P.method == "unet") & (P.frac == fr)].set_index("j")
        js = [j for j in a.index.intersection(b.index) if a.loc[j, "scar_pos"]]
        if js:
            mu, lo, hi = boot_ci(a.loc[js, "dice"].values - b.loc[js, "dice"].values)
            GAP.append(dict(frac=fr, gap=mu, lo=lo, hi=hi, n=len(js)))
    GAP = pd.DataFrame(GAP)
    if len(GAP) >= 2:
        lo_f, hi_f = GAP.frac.min(), GAP.frac.max()
        def gdiff(fr):
            a = P[(P.method == REF) & (P.frac == fr)].set_index("j"); b = P[(P.method == "unet") & (P.frac == fr)].set_index("j")
            return (a.dice - b.dice).dropna()
        g1, g2 = gdiff(lo_f), gdiff(hi_f)
        js = g1.index.intersection(g2.index)
        dd = g1.loc[js].values - g2.loc[js].values
        mu, lo, hi = boot_ci(dd)
        print(f"gap(frac={lo_f}) - gap(frac={hi_f}) = {mu:.3f} [95% CI {lo:.3f}, {hi:.3f}]  "
              f"-> {'WIDENS (supports claim 3)' if lo > 0 else 'not significantly wider'}")
    GAP.to_csv(OUT / "tables" / "gap_vs_unet.csv", index=False)

# ---- go/no-go verdict (the brief's early-warning trigger) ----
VERDICT = []
if len(TESTS):
    for fr in sorted(TESTS.frac.unique()):
        if fr >= 1.0:
            continue
        T_ = TESTS[TESTS.frac == fr].set_index("comparison")
        get = lambda c: T_.loc[c] if c in T_.index else None
        u, m_, sh = get(f"{REF} vs unet"), get(f"{REF} vs mt"), get(f"{REF} vs moscar_shuffled")
        VERDICT.append(dict(frac=fr,
            beats_unet=bool(u is not None and u.mean_diff_dice > 0 and u.ci_lo > 0),
            beats_shuffled=bool(sh is not None and sh.mean_diff_dice > 0 and sh.ci_lo > 0),
            not_worse_than_mt=bool(m_ is not None and m_.ci_hi > 0),
            d_unet=None if u is None else round(u.mean_diff_dice, 3), d_shuf=None if sh is None else round(sh.mean_diff_dice, 3),
            d_mt=None if m_ is None else round(m_.mean_diff_dice, 3)))
VERDICT = pd.DataFrame(VERDICT)
if len(VERDICT) and not NOPRIOR:
    print("\n=== GO / NO-GO (CI = 95% paired bootstrap over test patients) ===")
    print(VERDICT.to_string(index=False))
    go = bool((VERDICT.beats_unet & VERDICT.beats_shuffled).any())
    print("VERDICT:", "GO — the prior adds patient-specific information beyond UNet and the shuffled control; run stage='full'." if go else
          "NO-GO — the method does not beat both UNet and the shuffled control at any reduced label budget. "
          "Do not run the full grid; send these tables for a decision (method change or pivot).")
    VERDICT.to_csv(OUT / "tables" / "go_no_go.csv", index=False)

# stratified by Scar_Quality and centre (failure analysis)
for col in ["scar_quality", "center"]:
    if len(RES) and RES[col].notna().any():
        R_ = RES[RES.fold >= 0].copy()
        if col == "scar_quality" and pd.to_numeric(R_[col], errors="coerce").nunique() > 6:
            # CMR-MULTI 'Scar_Quality' is continuous (0..~360); its meaning is not documented -> report tertiles
            R_[col] = pd.qcut(pd.to_numeric(R_[col], errors="coerce").rank(method="first"), 3, labels=["low", "mid", "high"])
        st = (R_.groupby(["method", "frac", col]).dice.agg(["mean", "count"]).reset_index())
        st.to_csv(OUT / "tables" / f"stratified_{col}.csv", index=False)
        print(f"\nDice stratified by {col} (top rows):"); print(st.head(20).round(3).to_string(index=False))

# %%
# ===================== Cell 14 · figures =====================
COL = {"unet": "#7f7f7f", "mt": "#1f77b4", "moscar": "#d62728", "moscar_mt": "#9467bd", "mti_input": "#2ca02c",
       "moscar_absthr": "#bcbd22", "unet_sdf": "#8c564b", "mt_sdf": "#d62728", "unet_nocrop": "#17becf",
       "moscar_shuffled": "#ff7f0e", "moscar_nosdf": "#8c564b", "moscar_hard": "#e377c2", "moscar_noconf": "#17becf"}
_P = "prior" if CFG["prior_source"] == "thinning" else "motion"
NAME = {"unet": "UNet (sup.)", "mt": "Mean Teacher", "moscar": "Ours", "moscar_mt": "Ours + MT",
        "mti_input": f"{_P.capitalize()} as input", "moscar_shuffled": f"Ours, other patient's {_P}",
        "moscar_absthr": "Ours, fixed mm threshold (no cine)", "moscar_nosdf": "Ours w/o SDF",
        "moscar_hard": "Ours hard PL", "moscar_noconf": "Ours no conf.",
        "unet_sdf": "UNet + shape prior", "mt_sdf": "Mean Teacher + shape prior", "unet_nocrop": "UNet, no heart crop"}
if NOPRIOR:
    COL["mt"] = "#1f77b4"

if len(SUMMARY):
    # (a) label-efficiency curve — headline
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for m in CFG["curve_methods"] + [x for x in ["moscar_mt"] if x in SUMMARY.method.values]:
        g = SUMMARY[SUMMARY.method == m].sort_values("frac")
        if len(g):
            ax[0].plot(g.frac * 100, g.dice, "o-", color=COL[m], label=NAME[m])
            ax[0].fill_between(g.frac * 100, g.dice_lo, g.dice_hi, color=COL[m], alpha=0.15)
    ax[0].set_xscale("log"); ax[0].set_xticks([f * 100 for f in CFG["label_fracs"]]); ax[0].get_xaxis().set_major_formatter(plt.ScalarFormatter()); ax[0].xaxis.set_minor_formatter(plt.NullFormatter())
    ax[0].set_xlabel("% of training patients with scar labels"); ax[0].set_ylabel("scar Dice (patient-level, 95% CI)")
    ax[0].set_title("Label-efficiency curve"); ax[0].legend()
    if len(GAP):
        ax[1].errorbar(GAP.frac * 100, GAP.gap, yerr=[GAP.gap - GAP.lo, GAP.hi - GAP.gap], fmt="o-", color=COL[REF], capsize=4)
        ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xscale("log"); ax[1].set_xticks([f * 100 for f in CFG["label_fracs"]])
        ax[1].get_xaxis().set_major_formatter(plt.ScalarFormatter()); ax[1].xaxis.set_minor_formatter(plt.NullFormatter())
        ax[1].set_xlabel("% scar labels"); ax[1].set_ylabel(f"Δ Dice ({NAME[REF]} − UNet)"); ax[1].set_title("Gain vs label budget")
    savefig("fig_label_efficiency")

    # (b) boxplots per method at each label fraction
    nets = RES[RES.fold >= 0]
    fracs = sorted(nets.frac.unique())
    fig, ax = plt.subplots(1, len(fracs), figsize=(4.2 * len(fracs), 4), sharey=True)
    ax = np.atleast_1d(ax)
    for a_, fr in zip(ax, fracs):
        g = P[(P.frac == fr) & P.scar_pos.astype(bool)]
        ms = [m for m in COL if m in g.method.unique()]
        a_.boxplot([g[g.method == m].dice.dropna().values for m in ms], showmeans=True)
        a_.set_xticks(range(1, len(ms) + 1)); a_.set_xticklabels([NAME[m] for m in ms], rotation=60, ha="right")
        a_.set_title(f"{int(fr*100)}% labels")
    ax[0].set_ylabel("scar Dice per patient")
    savefig("fig_boxplots")

    # (c) ablation bar chart
    ab = SUMMARY[SUMMARY.frac.isin(CFG["ablation_fracs"])]
    if len(ab):
        fig, ax = plt.subplots(figsize=(11, 4))
        ms = [m for m in COL if m in ab.method.unique()]
        w = 0.8 / max(1, len(CFG["ablation_fracs"]))
        for k, fr in enumerate(sorted(CFG["ablation_fracs"])):
            g = ab[ab.frac == fr].set_index("method").reindex(ms)
            ax.bar(np.arange(len(ms)) + k * w, g.dice, w, yerr=[g.dice - g.dice_lo, g.dice_hi - g.dice], capsize=3,
                   label=f"{int(fr*100)}% labels")
        ax.set_xticks(np.arange(len(ms)) + w / 2); ax.set_xticklabels([NAME[m] for m in ms], rotation=30, ha="right")
        ax.set_ylabel("scar Dice"); ax.legend(); ax.set_title("Ablations and controls")
        savefig("fig_ablations")

    # (d) clinical agreement: Bland–Altman + scatter of scar burden, lowest label fraction
    frl = min(CFG["ablation_fracs"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for m in FIG3:
        g = P[(P.method == m) & (P.frac == frl)]
        if not len(g):
            continue
        mean_ = (g.burden_pred_pct + g.burden_gt_pct) / 2; diff = g.burden_pred_pct - g.burden_gt_pct
        ax[0].scatter(g.burden_gt_pct, g.burden_pred_pct, s=18, color=COL[m], label=f"{NAME[m]} CCC={ccc(g.burden_pred_pct, g.burden_gt_pct):.2f}")
        if m == REF:
            ax[1].scatter(mean_, diff, s=18, color=COL[m])
            md, sd = diff.mean(), diff.std()
            for v, ls in [(md, "-"), (md + 1.96 * sd, "--"), (md - 1.96 * sd, "--")]:
                ax[1].axhline(v, color="k", ls=ls, lw=0.8)
            ax[1].set_title(f"Bland–Altman, {NAME[REF]} @{int(frl*100)}%: bias {md:.2f} pp, LoA ±{1.96*sd:.2f}")
    lim = max(1, P.burden_gt_pct.max() * 1.1)
    ax[0].plot([0, lim], [0, lim], "k:"); ax[0].set_xlabel("GT scar burden (%)"); ax[0].set_ylabel("predicted (%)"); ax[0].legend(fontsize=8)
    ax[0].set_title(f"Scar burden agreement @{int(frl*100)}% labels"); ax[1].set_xlabel("mean burden (%)"); ax[1].set_ylabel("pred − GT (pp)")
    # (e) reliability diagram
    for m in FIG3:
        conf_all, y_all = [], []
        for fo in range(CFG["folds"]):
            pr = load_probs(f"{m}_f{int(frl*100):03d}_fold{fo}_s{CFG['seeds'][0]}")
            if pr is None:
                continue
            for j, (ps, pm) in pr.items():
                mk = masks(LGE[j]["lab"]); roi = ndi.binary_dilation(mk["myo"], iterations=2, structure=np.ones((1, 3, 3)))
                conf_all.append(ps[roi]); y_all.append(mk["scar"][roi].astype(float))
        if conf_all:
            e, _, (c, a_, n) = calib(np.concatenate(conf_all), np.concatenate(y_all))
            ax[2].plot(c, a_, "o-", color=COL[m], label=f"{NAME[m]} ECE={e:.3f}")
    ax[2].plot([0, 1], [0, 1], "k:"); ax[2].set_xlabel("predicted scar probability"); ax[2].set_ylabel("observed frequency")
    ax[2].set_title("Reliability (myocardial ROI)"); ax[2].legend(fontsize=8)
    savefig("fig_clinical_calibration")

    # (f) qualitative overlays at the lowest label fraction
    fold0 = 0
    prs = {m: load_probs(f"{m}_f{int(frl*100):03d}_fold{fold0}_s{CFG['seeds'][0]}") for m in FIG3}
    if all(v is not None for v in prs.values()):
        cand = sorted(prs[REF], key=lambda j: -masks(LGE[j]["lab"])["scar"].sum())[:3]
        fig, ax = plt.subplots(len(cand), 5, figsize=(16, 3.3 * len(cand)))
        ax = np.atleast_2d(ax)
        for r_, j in enumerate(cand):
            mk = masks(LGE[j]["lab"]); k = int(np.argmax(mk["scar"].reshape(len(mk["scar"]), -1).sum(1)))
            im = LGE[j]["img"][k].astype(np.float32)
            ys, xs = np.nonzero(mk["myo"][k]); cy, cx = int(ys.mean()), int(xs.mean()); h = 64 if CFG["crop"] >= 256 else 32
            win = (slice(max(0, cy - h), cy + h), slice(max(0, cx - h), cx + h))
            ax[r_, 0].imshow(im[win], cmap="gray"); ax[r_, 0].set_title("LGE")
            ax[r_, 1].imshow(im[win], cmap="gray"); ax[r_, 1].contour(mk["scar"][k][win], colors="r"); ax[r_, 1].set_title("GT")
            for c_, m in enumerate(FIG3):
                sc, _ = postprocess(*prs[m][j])
                d = 2 * (sc[k] & mk["scar"][k]).sum() / (sc[k].sum() + mk["scar"][k].sum() + 1e-9)
                ax[r_, 2 + c_].imshow(im[win], cmap="gray"); ax[r_, 2 + c_].contour(mk["scar"][k][win], colors="r", linewidths=0.8)
                ax[r_, 2 + c_].contour(sc[k][win], colors="c", linewidths=0.8); ax[r_, 2 + c_].set_title(f"{NAME[m]}\nslice Dice {d:.2f}", fontsize=10)
        for a_ in ax.ravel():
            a_.axis("off")
        savefig("fig_qualitative")

    # (g) training curves, fold 0, lowest fraction
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for m in FIG3:
        hf = RUNS / f"{m}_f{int(frl*100):03d}_fold0_s{CFG['seeds'][0]}" / "hist.json"
        if hf.exists():
            h = json.load(open(hf))
            ax[0].plot(h["it"], h["loss"], color=COL[m], label=NAME[m]); ax[1].plot(h["it"], h["val_dice"], color=COL[m], label=NAME[m])
    ax[0].set_title("training loss"); ax[1].set_title("validation scar Dice"); ax[0].set_xlabel("iteration"); ax[1].set_xlabel("iteration"); ax[1].legend()
    savefig("fig_training_curves")

# %%
# ===================== Cell 15 · external test: EMIDEC + MyoPS (frozen 5-fold ensembles, LGE only) =====================
# Nothing here is trained or tuned on EMIDEC/MyoPS. Run once, after the CMR-MULTI settings are final.
# input-prior methods (mti_input) are excluded: they need inputs the external datasets do not have.
def raw_label_values(lst, n=4):
    vals = set()
    for _, _, pa in lst[:n]:
        a = np.asarray(nib.load(str(pa)).dataobj)
        vals |= set(np.unique(np.round(a)).astype(int).tolist())
    return sorted(vals)

def map_emidec(lab):           # 0 bg, 1 LV cavity, 2 normal myocardium, 3 infarction, 4 no-reflow
    out = np.zeros(lab.shape, np.int32)
    out[lab == 1] = 1; out[lab == 2] = 2; out[(lab == 3) | (lab == 4)] = 3
    return out

def map_myops(lab):            # 200 normal myo, 500 LV cavity, 600 RV cavity, 1220 edema, 2221 scar
    out = np.zeros(lab.shape, np.int32)
    out[lab == 500] = 1; out[(lab == 200) | (lab == 1220)] = 2; out[lab == 2221] = 3; out[lab == 600] = 4
    return out                 # edema is myocardium, NOT scar

EXPECTED = {"EMIDEC": ({0, 1, 2, 3, 4}, map_emidec), "MyoPS": ({0, 200, 500, 600, 1220, 2221}, map_myops)}
EXT = {}
for ds, lst in EXT_FILES.items():
    if not lst:
        continue
    vals = raw_label_values(lst)
    exp, mapper = EXPECTED[ds]
    if max(vals) > 10:                       # value set decides, whatever the folder was called
        exp, mapper = EXPECTED["MyoPS"]
    elif max(vals) <= 4:
        exp, mapper = EXPECTED["EMIDEC"]
    print(f"{ds}: raw label values {vals} -> using {'MyoPS' if mapper is map_myops else 'EMIDEC'} mapping")
    if not set(vals) <= exp:
        print(f"  WARNING: unexpected label values {sorted(set(vals) - exp)}; check the mapping before reporting.")
    t0 = time.time()
    EXT[ds] = {name: prep_volume(pi, pa, f"ext_{ds}_{name}", mapper) for name, pi, pa in lst}
    vols = EXT[ds]
    npos = sum(masks(d["lab"])["scar"].any() for d in vols.values())
    edge = np.mean([masks(d["lab"])["myo"][:, [0, -1], :].any() or masks(d["lab"])["myo"][:, :, [0, -1]].any()
                    for d in vols.values()])
    print(f"  {len(vols)} cases ({npos} with scar, {len(vols)-npos} without) prepared in {time.time()-t0:.0f}s; "
          f"myocardium touching crop border in {edge*100:.0f}% of cases")
    if ds == "EMIDEC":
        bad = [n for n, d in vols.items() if (n[5] == "P") != bool(masks(d["lab"])["scar"].any())]
        print(f"  sanity: P-cases with scar / N-cases without scar mismatches = {len(bad)} {bad[:5]}")

def fold_ensemble(method, frac):
    paths = [RUNS / f"{method}_f{int(frac*100):03d}_fold{fo}_s{s}" / "best.pt"
             for s in CFG["seeds"] for fo in range(CFG["folds"])]
    if not all(p.exists() and (p.parent / "done.json").exists() for p in paths):
        return None
    return [load_ckpt(UNet2Head(1, CFG["width"]).to(DEV), p) for p in paths]

# stage 1 on external data: ensemble of the 5 fold localisers (never trained on EMIDEC / MyoPS)
LOCS_ALL = [train_localizer(f_) for f_ in range(CFG["folds"])]
EXT_CENTERS, EXT_LOC = {}, []
for ds, vols in EXT.items():
    for name, d in vols.items():
        c_, _, inf_ = locate(LOCS_ALL, d["img"], d.get("valid"), d["zsp"], return_info=True)
        EXT_CENTERS[(ds, name)] = c_
        g_ = gt_center(d); myo_ = masks(d["lab"])["myo"]
        EXT_LOC.append(dict(dataset=ds, case=name, centre_err_mm=float(np.hypot(c_[0] - g_[0], c_[1] - g_[1])) * CFG["spacing"],
                            roi_myo_coverage=float(crop_roi(myo_.astype(np.uint8), c_, CFG["roi"]).sum() / max(1, myo_.sum())),
                            fallback=inf_["fallback"]))
EXTLOC = pd.DataFrame(EXT_LOC)
if len(EXTLOC):
    EXTLOC.to_csv(OUT / "tables" / "localisation_external.csv", index=False)
    print(EXTLOC.groupby("dataset").agg(centre_err_mm_median=("centre_err_mm", "median"),
                                        centre_err_mm_max=("centre_err_mm", "max"),
                                        n_cases=("case", "count"),
                                        n_coverage_below_90=("roi_myo_coverage", lambda v: int((v < 0.9).sum())),
                                        n_fallback=("fallback", lambda v: int((v != "none").sum())),
                                        roi_coverage_median=("roi_myo_coverage", "median"),
                                        roi_coverage_min=("roi_myo_coverage", "min")).round(3).to_string())

EXT_ROWS = []
ext_methods = [m for m in CFG["ext_methods"] if not METHODS[m]["input_motion"]]
ext_fracs = sorted(set(CFG["label_fracs"]) | set(CFG["ablation_fracs"]))
for m in ext_methods:
    for fr in ext_fracs:
        for ds, vols in EXT.items():
            f = EXTDIR / f"{ds}_{m}_f{int(fr*100):03d}.csv"
            if f.exists():
                EXT_ROWS.append(pd.read_csv(f)); continue
            models = fold_ensemble(m, fr)
            if models is None:
                continue
            rows = []
            for name, d in vols.items():
                ps, pm = predict_roi(models, d, EXT_CENTERS[(ds, name)])
                r = volume_metrics(d, ps, pm)
                r.update(case=name, dataset=ds, method=m, frac=fr)
                rows.append(r)
            df = pd.DataFrame(rows); df.to_csv(f, index=False); EXT_ROWS.append(df)
            del models; torch.cuda.empty_cache()
EXTRES = pd.concat(EXT_ROWS, ignore_index=True) if EXT_ROWS else pd.DataFrame()
EXTRES.to_csv(OUT / "tables" / "external_case_metrics.csv", index=False)

ext_summ, ext_tests = [], []
if len(EXTRES):
    for (ds, m, fr), g in EXTRES.groupby(["dataset", "method", "frac"]):
        pos, neg = g[g.scar_pos.astype(bool)], g[~g.scar_pos.astype(bool)]
        row = dict(dataset=ds, method=m, frac=fr, n_pos=len(pos), n_neg=len(neg))
        for met in ["dice", "iou", "hd95_mm", "assd_mm", "burden_abs_err_pp", "vol_abs_err_ml", "ece", "myo_dice"]:
            mu, lo, hi = boot_ci(pos[met] if met not in ("ece", "myo_dice") else g[met])
            row[met], row[met + "_lo"], row[met + "_hi"] = mu, lo, hi
        row["burden_ccc"] = ccc(g.burden_pred_pct, g.burden_gt_pct)
        if len(neg):
            row["normal_fp_rate"] = float((neg.vol_pred_ml > CFG["ext_fp_ml"]).mean())
            row["normal_fp_ml_mean"] = float(neg.vol_pred_ml.mean())
            y = g.scar_pos.astype(int).values
            row["patient_detect_auroc"] = roc_auc_score(y, g.vol_pred_ml.values) if 0 < y.mean() < 1 else np.nan
        ext_summ.append(row)
    for (ds, fr), g in EXTRES.groupby(["dataset", "frac"]):
        A = g[g.method == REF].set_index("case")
        if not len(A):
            continue
        comps = []
        for b in sorted(g.method.unique()):
            if b == REF:
                continue
            Bm = g[g.method == b].set_index("case")
            cs = [c for c in A.index.intersection(Bm.index) if A.loc[c, "scar_pos"]]
            if len(cs) < 5:
                continue
            dd = A.loc[cs, "dice"].values - Bm.loc[cs, "dice"].values
            try:
                p = stats.wilcoxon(dd, zero_method="zsplit").pvalue
            except ValueError:
                p = 1.0
            mu, lo, hi = boot_ci(dd)
            comps.append(dict(dataset=ds, frac=fr, comparison=f"{REF} vs {b}", n=len(cs), mean_diff_dice=mu,
                              ci_lo=lo, ci_hi=hi, wins=int((dd > 0).sum()), losses=int((dd < 0).sum()), p_wilcoxon=p))
        if comps:
            for c, a in zip(comps, holm([c["p_wilcoxon"] for c in comps])):
                c["p_holm"] = a
            ext_tests += comps
EXTSUM = pd.DataFrame(ext_summ); EXTTEST = pd.DataFrame(ext_tests)
EXTSUM.to_csv(OUT / "tables" / "external_summary_ci.csv", index=False)
EXTTEST.to_csv(OUT / "tables" / "external_paired_tests.csv", index=False)
if len(EXTSUM):
    cols = [c for c in ["dataset", "method", "frac", "n_pos", "n_neg", "dice", "dice_lo", "dice_hi", "myo_dice", "hd95_mm",
                        "burden_abs_err_pp", "burden_ccc", "ece", "normal_fp_rate", "patient_detect_auroc"] if c in EXTSUM]
    print(EXTSUM[cols].sort_values(["dataset", "frac", "method"]).round(3).to_string(index=False))
if len(EXTTEST):
    print(EXTTEST.round(4).to_string(index=False))

# qualitative external check: full image + ROI box, and ROI with GT vs predicted scar (reference method, most labels)
if EXT and len(EXTRES):
    fr_q = max(EXTRES[EXTRES.method == REF].frac) if (EXTRES.method == REF).any() else None
    mods_q = fold_ensemble(REF, fr_q) if fr_q is not None else None
    if mods_q:
        fig, ax = plt.subplots(len(EXT), 6, figsize=(20, 3.6 * len(EXT)))
        ax = np.atleast_2d(ax)
        for r_, (ds, vols) in enumerate(EXT.items()):
            pos_cases = [n for n, d in vols.items() if masks(d["lab"])["scar"].any()][:3]
            for c_i, name in enumerate(pos_cases):
                d = vols[name]; c_ = EXT_CENTERS[(ds, name)]
                ps, pm = predict_roi(mods_q, d, c_)
                k = int(np.argmax(masks(d["lab"])["scar"].reshape(len(d["lab"]), -1).sum(1)))
                a0, a1 = ax[r_, 2 * c_i], ax[r_, 2 * c_i + 1]
                a0.imshow(d["img"][k].astype(np.float32), cmap="gray"); h_ = CFG["roi"] // 2
                a0.add_patch(plt.Rectangle((c_[1] - h_, c_[0] - h_), 2 * h_, 2 * h_, fill=False, ec="c"))
                a0.contour(masks(d["lab"])["myo"][k], colors="y", linewidths=0.6); a0.set_title(f"{ds} {name}: ROI", fontsize=8)
                roi_img = roi_input(d, c_, CFG["roi"])[k]
                a1.imshow(roi_img, cmap="gray")
                a1.contour(crop_roi(masks(d["lab"])["scar"], c_, CFG["roi"])[k], colors="r", linewidths=0.8)
                a1.contour(crop_roi(postprocess(ps, pm)[0], c_, CFG["roi"])[k], colors="c", linewidths=0.8)
                a1.set_title("GT scar (red) vs pred (cyan)", fontsize=8)
            for a_ in ax[r_]:
                a_.axis("off")
        savefig("fig_external_qualitative")

if len(EXTSUM):
    dss = sorted(EXTSUM.dataset.unique())
    fig, ax = plt.subplots(1, len(dss) + 1, figsize=(5.2 * (len(dss) + 1), 4.2))
    for a_, ds in zip(ax, dss):
        for m in list(dict.fromkeys(CFG["curve_methods"] + CFG["ext_methods"])):
            g = EXTSUM[(EXTSUM.dataset == ds) & (EXTSUM.method == m)].sort_values("frac")
            if len(g) > 1:
                a_.plot(g.frac * 100, g.dice, "o-", color=COL[m], label=NAME[m])
                a_.fill_between(g.frac * 100, g.dice_lo, g.dice_hi, color=COL[m], alpha=0.15)
        a_.set_xscale("log"); a_.set_xticks([f * 100 for f in CFG["label_fracs"]])
        a_.get_xaxis().set_major_formatter(plt.ScalarFormatter()); a_.xaxis.set_minor_formatter(plt.NullFormatter())
        a_.set_title(f"External: {ds} (frozen, no cine)"); a_.set_xlabel("% scar labels used in CMR-MULTI training")
        a_.set_ylabel("scar Dice (scar-positive cases)"); a_.legend(fontsize=8)
    g = EXTSUM[(EXTSUM.frac == min(ext_fracs)) & EXTSUM.get("normal_fp_rate", pd.Series(dtype=float)).notna()] \
        if "normal_fp_rate" in EXTSUM else pd.DataFrame()
    if len(g):
        g = g.groupby("method").normal_fp_rate.mean()
        g = pd.DataFrame({"normal_fp_rate": g}).reindex([m for m in COL if m in g.index])
        ax[-1].bar([NAME[m] for m in g.index], g.normal_fp_rate * 100, color=[COL[m] for m in g.index])
        ax[-1].set_ylabel(f"% normal hearts with > {CFG['ext_fp_ml']} mL predicted scar")
        ax[-1].set_title(f"False positives on normal hearts @{int(min(ext_fracs)*100)}% labels")
        ax[-1].tick_params(axis="x", rotation=45)
    else:
        ax[-1].axis("off")
    savefig("fig_external")

# %%
# ===================== Cell 16 · LaTeX tables + acceptance checklist =====================
def fmt(r, met, nd=3):
    return f"{r[met]:.{nd}f} [{r[met+'_lo']:.{nd}f}, {r[met+'_hi']:.{nd}f}]"
if len(SUMMARY):
    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Labels & Method & Dice & HD95 (mm) & ASSD (mm) & Burden err (pp) & CCC & ECE \\", r"\midrule"]
    for fr in sorted(SUMMARY.frac.unique(), reverse=True):
        for _, r in SUMMARY[SUMMARY.frac == fr].iterrows():
            lines.append(f"{int(fr*100)}\\% & {NAME.get(r.method, r.method)} & {fmt(r,'dice')} & {r.hd95_mm:.1f} & {r.assd_mm:.1f} & "
                         f"{r.burden_abs_err_pp:.2f} & {r.burden_ccc:.2f} & {r.ece:.3f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"; lines.append(r"\end{tabular}")
    open(OUT / "tables" / "main_table.tex", "w").write("\n".join(lines))
    print("\n".join(lines))

if len(EXTSUM):
    lines = [r"\begin{tabular}{lllccccc}", r"\toprule",
             r"Dataset & Labels & Method & Dice & HD95 (mm) & Burden err (pp) & FP normals & ECE \\", r"\midrule"]
    for (ds, fr), g in EXTSUM.sort_values(["dataset", "frac"], ascending=[True, False]).groupby(["dataset", "frac"], sort=False):
        for _, r in g.iterrows():
            fp = f"{r.normal_fp_rate*100:.0f}\\%" if "normal_fp_rate" in r and pd.notna(r.get("normal_fp_rate")) else "--"
            lines.append(f"{ds} & {int(fr*100)}\\% & {NAME.get(r.method, r.method)} & {fmt(r,'dice')} & {r.hd95_mm:.1f} & "
                         f"{r.burden_abs_err_pp:.2f} & {fp} & {r.ece:.3f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"; lines.append(r"\end{tabular}")
    open(OUT / "tables" / "external_table.tex", "w").write("\n".join(lines))

chk = []
if CFG["prior_source"] == "motion":
    chk.append(("Gate A: pairing match rate", f"{match_rate*100:.0f}% ({len(PAIR)} patients)", len(PAIR) >= CFG["min_paired"]))
elif CFG["prior_source"] == "thinning":
    chk.append(("Cine normative cohort size", f"{NORM['n_patients']} patients ({NORM['cohort']})", NORM["n_patients"] >= 20))
if not NOPRIOR:
    chk.append(("Gate B: pseudo-label AUROC (own vs other patient)", f"{auc_real:.3f} vs {auc_shuf:.3f}", auc_real > 0.6 and auc_real - auc_shuf > 0.05))
n_lge_scar = sum(scar_pos.values())
chk.append(("Heart localisation (CV): ROI keeps >= 90% of myocardium in every patient",
            f"min coverage {LOCDF.roi_myo_coverage.min()*100:.1f}%, median centre error {LOCDF.centre_err_mm.median():.1f} mm",
            bool(LOCDF.roi_myo_coverage.min() >= 0.9)))
if "EXTLOC" in globals() and len(EXTLOC):
    for ds, g_ in EXTLOC.groupby("dataset"):
        chk.append((f"Heart localisation ({ds}): ROI keeps >= 90% of myocardium in >= 95% of cases",
                    f"median {g_.roi_myo_coverage.median()*100:.1f}%, {(g_.roi_myo_coverage < 0.9).sum()}/{len(g_)} cases below 90%, "
                    f"fallback {(g_.fallback != 'none').sum()}",
                    bool((g_.roi_myo_coverage >= 0.9).mean() >= 0.95)))
chk.append(("Labelled LGE patients (scar-positive)", f"{len(ALL)} ({n_lge_scar})", len(ALL) >= 40))
if CFG["prior_source"] == "thinning" and len(TESTS):
    for fr in sorted(CFG["ablation_fracs"]):
        t = TESTS[(TESTS.frac == fr) & (TESTS.comparison == "moscar vs moscar_absthr")]
        if len(t):
            chk.append((f"Cine norm > fixed mm threshold @ {int(fr*100)}%", f"Δ={t.mean_diff_dice.iloc[0]:.3f}",
                        bool(t.mean_diff_dice.iloc[0] > 0)))
n_done = sum((RUNS / f"{m}_f{int(fr*100):03d}_fold{fo}_s{s}" / "done.json").exists() for m, fr, fo, s in GRID)
chk.append(("Experiment grid complete", f"{n_done}/{len(GRID)} runs", n_done == len(GRID)))
for fr in sorted(set(CFG["ablation_fracs"]) | {min(CFG["label_fracs"])}):
    for other in ["unet", "mt", "unet_sdf", "moscar_shuffled"]:
        if other == REF:
            continue
        t = TESTS[(TESTS.frac == fr) & (TESTS.comparison == f"{REF} vs {other}")] if len(TESTS) else pd.DataFrame()
        if not len(t):
            continue
        ok = t.mean_diff_dice.iloc[0] > 0 and t.p_holm.iloc[0] < 0.05
        chk.append((f"{NAME[REF]} > {NAME[other]} @ {int(fr*100)}% (Holm p<0.05)",
                    f"Δ={t.mean_diff_dice.iloc[0]:.3f} [{t.ci_lo.iloc[0]:.3f}, {t.ci_hi.iloc[0]:.3f}], p_holm={t.p_holm.iloc[0]:.3g}",
                    bool(ok)))
for _, r_ in (CASC.iterrows() if len(CASC) else []):
    chk.append((f"Cascade helps: UNet with heart crop > {NAME.get(r_.comparison.split(' vs ')[1], 'no crop')} @ {int(r_.frac*100)}% (Holm p<0.05)",
                f"Δ={r_.mean_diff_dice:.3f} [{r_.ci_lo:.3f}, {r_.ci_hi:.3f}], p_holm={r_.p_holm:.3g}",
                bool(r_.mean_diff_dice > 0 and r_.p_holm < 0.05)))
if isinstance(GAP, pd.DataFrame) and len(GAP) >= 2:
    gs = GAP.sort_values("frac")
    chk.append(("Gap vs UNet positive at lowest budget and wider than at 100%", f"{gs.gap.round(3).tolist()} (low→high %)",
                bool(gs.gap.iloc[0] > 0 and gs.lo.iloc[0] > 0 and gs.gap.iloc[0] > gs.gap.iloc[-1])))
for ds in (sorted(EXTTEST.dataset.unique()) if len(EXTTEST) else []):
    fr = min(EXTTEST[EXTTEST.dataset == ds].frac)
    t = EXTTEST[(EXTTEST.dataset == ds) & (EXTTEST.frac == fr) & (EXTTEST.comparison == f"{REF} vs unet")]
    if len(t):
        chk.append((f"External {ds}: {NAME[REF]} > UNet @ {int(fr*100)}% (Holm p<0.05)",
                    f"Δ={t.mean_diff_dice.iloc[0]:.3f}, p_holm={t.p_holm.iloc[0]:.3g}",
                    bool(t.mean_diff_dice.iloc[0] > 0 and t.p_holm.iloc[0] < 0.05)))
    t = EXTTEST[(EXTTEST.dataset == ds) & (EXTTEST.frac == fr) & (EXTTEST.comparison == f"{REF} vs mt")]
    if len(t):
        chk.append((f"External {ds}: {NAME[REF]} > Mean Teacher @ {int(fr*100)}% (Holm p<0.05)",
                    f"Δ={t.mean_diff_dice.iloc[0]:.3f}, p_holm={t.p_holm.iloc[0]:.3g}",
                    bool(t.mean_diff_dice.iloc[0] > 0 and t.p_holm.iloc[0] < 0.05)))
if len(EXTSUM) and "normal_fp_rate" in EXTSUM:
    for ds in sorted(EXTSUM.dataset.unique()):                 # one row per (dataset, method) -> scalar lookups
        g = EXTSUM[(EXTSUM.dataset == ds) & EXTSUM.normal_fp_rate.notna()]
        if not len(g):
            continue
        g = g[g.frac == g.frac.min()].drop_duplicates("method").set_index("method")
        if {REF, "unet"} <= set(g.index):
            a_, b_ = float(g.at[REF, "normal_fp_rate"]), float(g.at["unet", "normal_fp_rate"])
            chk.append((f"{ds} scar-free cases: {NAME[REF]} FP rate ≤ UNet", f"{a_:.2f} vs {b_:.2f}", bool(a_ <= b_)))
CHK = pd.DataFrame(chk, columns=["check", "value", "pass"])
CHK.to_csv(OUT / "tables" / "acceptance_checklist.csv", index=False)
print(CHK.to_string(index=False))
print("\nAll numbers above come from this run's files in", OUT, "— report them as-is; do not edit by hand.")
print("Still needed for the paper (outside this T4 notebook): an nnU-Net v2 baseline at matched label budgets, and a "
      "per-centre (leave-one-vendor-out) split if centre metadata becomes available.")
# zip the paper assets so they download in one click from the Output panel
_assets = OUT.parent / "_assets"; shutil.rmtree(_assets, ignore_errors=True)
for sub in ["figs", "tables"]:
    shutil.copytree(OUT / sub, _assets / sub)
shutil.make_archive(str(OUT.parent / "lge_scar_paper_assets"), "zip", _assets)
shutil.rmtree(_assets, ignore_errors=True)
print("paper assets:", OUT.parent / "lge_scar_paper_assets.zip")
