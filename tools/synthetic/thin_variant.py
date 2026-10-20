"""Thin the LGE wall inside the scar sector (chronic-MI-like) in the official-layout synthetic tree; also unpair cine numbering."""
import sys, shutil, numpy as np, nibabel as nib
from pathlib import Path
from scipy import ndimage as ndi
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists(): shutil.rmtree(dst)
shutil.copytree(src, dst)
root = dst / "cmr-multi-dataset" / "CMR-MULTI" / "LGE_MULTI"
n = 0
for an in sorted(root.glob("SAX_*/anno/*.nii.gz")):
    im_p = an.parent.parent / "image" / an.name
    L = nib.load(str(an)); lab = np.asarray(L.dataobj).astype(np.int16)
    I = nib.load(str(im_p)); img = np.asarray(I.dataobj).astype(np.float32)
    for z in range(lab.shape[2]):
        sl = lab[..., z]; sc = sl == 3
        if not sc.any() or not (sl == 1).any(): continue
        cy, cx = ndi.center_of_mass(sl == 1)
        yy, xx = np.mgrid[:sl.shape[0], :sl.shape[1]]
        r = np.hypot(yy - cy, xx - cx); th = np.arctan2(yy - cy, xx - cx)
        wall = (sl == 2) | sc
        thb = (np.round(th / (2 * np.pi) * 36) % 36).astype(int)
        for b in np.unique(thb[sc]):
            m = wall & (thb == b)
            if m.sum() < 3: continue
            r5, r95 = np.percentile(r[m], [5, 95])
            cut = m & (r > r5 + 0.45 * (r95 - r5))
            sl[cut] = 0; img[..., z][cut] = 0.1
        lab[..., z] = sl
    nib.save(nib.Nifti1Image(lab, L.affine), str(an)); nib.save(nib.Nifti1Image(img, I.affine), str(im_p)); n += 1
print("thinned", n, "LGE volumes")
