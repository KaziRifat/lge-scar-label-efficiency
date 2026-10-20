"""Synthetic stand-in for CMR-MULTI (structure + label IDs from the dataset card) for smoke testing only."""
import sys, numpy as np, nibabel as nib, pandas as pd
from pathlib import Path
out = Path(sys.argv[1]); rng = np.random.RandomState(0)
for p in ["LGE_MULTI/SAX_TR/image", "LGE_MULTI/SAX_TR/anno", "CINE_MULTI/SAX_TR/image", "CINE_MULTI/SAX_TR/anno"]:
    (out / p).mkdir(parents=True, exist_ok=True)
H, W, Z, T, sp = 120, 116, 7, 12, 1.5
yy, xx = np.mgrid[0:H, 0:W]
def ring(cy, cx, rin, rout, scar_ang, scar_on, contraction):
    r = np.hypot(yy - cy, xx - cx); th = np.mod(np.arctan2(yy - cy, xx - cx), 2 * np.pi)
    in_scar = scar_on & (np.mod(th - scar_ang, 2 * np.pi) < np.radians(70))
    c = np.where(in_scar, 0.0, contraction)
    ri, ro = rin * (1 - c), rout * (1 - 0.45 * c)
    lv = r < ri; myo = (r >= ri) & (r < ro)
    rv = np.hypot(yy - cy, xx - (cx + rout + 9 * (1 - 0.3 * contraction))) < 9 * (1 - 0.3 * contraction)
    return lv, myo, rv, in_scar & myo
rows = []
for k in range(12):
    cy, cx = 60 + rng.randint(-4, 5), 58 + rng.randint(-4, 5)
    has_scar = k % 4 != 3
    ang = rng.uniform(0, 2 * np.pi)
    aff = np.diag([sp, sp, 8.0, 1.0])
    # cine
    img = np.zeros((H, W, Z, T), np.float32); lab = np.zeros((H, W, Z, T), np.int16)
    for z in range(Z):
        scale = 1 - 0.06 * z
        for t in range(T):
            s = np.sin(np.pi * t / T) ** 2 * 0.35
            lv, myo, rv, _ = ring(cy, cx, 14 * scale, 22 * scale, ang, has_scar and 1 <= z <= 5, s)
            im = 0.15 + 0.75 * lv + 0.2 * myo + 0.7 * rv + rng.randn(H, W) * 0.03
            img[..., z, t] = im
            if t in (0, T // 2):
                lab[..., z, t] = 1 * myo + 2 * lv + 3 * rv
    nib.save(nib.Nifti1Image(img, aff), out / f"CINE_MULTI/SAX_TR/image/P{k+1:03d}_cine_sax.nii.gz")
    nib.save(nib.Nifti1Image(lab, aff), out / f"CINE_MULTI/SAX_TR/anno/P{k+1:03d}_cine_sax.nii.gz")
    if k >= 10:
        continue
    # LGE (shifted centre, same patient geometry)
    dy, dx = rng.randint(-5, 6), rng.randint(-5, 6)
    limg = np.zeros((H, W, Z), np.float32); llab = np.zeros((H, W, Z), np.int16)
    for z in range(Z):
        scale = 1 - 0.06 * z
        lv, myo, rv, sc = ring(cy + dy, cx + dx, 14 * scale, 22 * scale, ang, has_scar and 1 <= z <= 5, 0.0)
        limg[..., z] = 0.1 + 0.6 * lv + 0.15 * myo + 0.65 * sc + 0.4 * rv + rng.randn(H, W) * 0.05
        llab[..., z] = 1 * lv + 2 * (myo & ~sc) + 3 * sc + 4 * rv
    nm = f"Case_{k+1:03d}.nii.gz"
    nib.save(nib.Nifti1Image(limg, aff), out / f"LGE_MULTI/SAX_TR/image/{nm}")
    nib.save(nib.Nifti1Image(llab, aff), out / f"LGE_MULTI/SAX_TR/anno/{nm}")
    rows.append(dict(image_path=f"LGE_MULTI/SAX_TR/image/{nm}", anno_path=f"LGE_MULTI/SAX_TR/anno/{nm}",
                     Scar_Quality=["good", "fair"][k % 2]))
with pd.ExcelWriter(out / "LGE_MULTI/dataset.xlsx") as w:
    pd.DataFrame(rows).to_excel(w, sheet_name="SAX", index=False)
print("synthetic data written to", out)

# ---------------- EMIDEC-like and zipped MyoPS-like external sets (Kaggle-style nesting) ----------------
import zipfile, shutil
inp = out.parent / "kaggle_input"
if inp.exists(): shutil.rmtree(inp)
shutil.copytree(out, inp / "cmr-multi" / "CMR-MULTI")
def ext_case(seed, has_scar):
    r = np.random.RandomState(seed)
    cy, cx = 60 + r.randint(-4, 5), 58 + r.randint(-4, 5); ang = r.uniform(0, 2*np.pi)
    im = np.zeros((H, W, 6), np.float32); lb = np.zeros((H, W, 6), np.int16)
    for z in range(6):
        lv, myo, rv, sc = ring(cy, cx, 14*(1-0.05*z), 22*(1-0.05*z), ang, has_scar and 1 <= z <= 4, 0.0)
        im[..., z] = 0.1 + 0.6*lv + 0.15*myo + 0.65*sc + 0.4*rv + r.randn(H, W)*0.05
        lb[..., z] = 1*lv + 2*(myo & ~sc) + 3*sc + 4*rv
    return np.rot90(im, 1, (0, 1)).copy(), np.rot90(lb, 1, (0, 1)).copy()     # different in-plane orientation
em = inp / "emidec-dataset" / "emidec-dataset-1.0.1"
for k in range(8):
    c = "P" if k < 5 else "N"; nm = f"Case_{c}{k+1:03d}"
    im, lb = ext_case(100 + k, c == "P")
    lb_em = np.where(lb == 4, 0, lb)                               # EMIDEC has no RV label
    lb_em = np.where((lb_em == 3) & (np.random.RandomState(k).rand(*lb.shape) < 0.1), 4, lb_em)  # some no-reflow
    for sub, arr in [("Images", im), ("Contours", lb_em.astype(np.int16))]:
        (em / nm / sub).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr, np.diag([1.4, 1.4, 10, 1])), em / nm / sub / f"{nm}.nii.gz")
    (em / nm / f"{nm}.txt").write_text("synthetic")
mp = inp / "myops-2020" / "MyoPS 2020 Dataset"; mp.mkdir(parents=True)
tmp = out.parent / "_myops_tmp"; shutil.rmtree(tmp, ignore_errors=True); (tmp / "train25").mkdir(parents=True); (tmp / "gd").mkdir()
code = {0: 0, 1: 500, 2: 200, 3: 2221, 4: 600}
for k in range(6):
    im, lb = ext_case(200 + k, k != 5)          # one scar-free MyoPS case (reproduces the v1 crash)
    m = np.vectorize(code.get)(lb).astype(np.int16)
    m[(m == 200) & (np.random.RandomState(k).rand(*m.shape) < 0.05)] = 1220   # some edema
    nib.save(nib.Nifti1Image(im, np.diag([1.2, 1.2, 12, 1])), tmp / "train25" / f"myops_training_{101+k}_DE.nii.gz")
    nib.save(nib.Nifti1Image(im * 0.5, np.diag([1.2, 1.2, 12, 1])), tmp / "train25" / f"myops_training_{101+k}_C0.nii.gz")
    nib.save(nib.Nifti1Image(m, np.diag([1.2, 1.2, 12, 1])), tmp / "gd" / f"myops_training_{101+k}_gd.nii.gz")
for zname, folder, arc in [("train25.zip", tmp / "train25", "train25"), ("train25_myops_gd.zip", tmp / "gd", "train25_myops_gd")]:
    with zipfile.ZipFile(mp / zname, "w") as zf:
        for f in folder.iterdir():
            zf.write(f, f"{arc}/{f.name}")
shutil.rmtree(tmp)
print("kaggle-style input tree at", inp)
