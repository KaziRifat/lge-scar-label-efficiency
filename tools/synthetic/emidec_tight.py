"""Make synthetic EMIDEC look like the real one: tight FOV around the heart and a different intensity scale."""
import sys, shutil, numpy as np, nibabel as nib
from pathlib import Path
from scipy import ndimage as ndi
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists(): shutil.rmtree(dst)
shutil.copytree(src, dst)
for img_p in sorted(dst.glob("emidec-dataset/**/Images/*.nii.gz")):
    lab_p = img_p.parent.parent / "Contours" / img_p.name
    I, L = nib.load(str(img_p)), nib.load(str(lab_p))
    im, lb = np.asarray(I.dataobj).astype(np.float32), np.asarray(L.dataobj).astype(np.int16)
    cy, cx, _ = [int(v) for v in ndi.center_of_mass(lb > 0)]
    h = 36
    sl = (slice(max(0, cy - h), cy + h), slice(max(0, cx - h), cx + h))
    nib.save(nib.Nifti1Image(im[sl] * 900.0 + 50, I.affine), str(img_p))
    nib.save(nib.Nifti1Image(lb[sl], L.affine), str(lab_p))
print("tight EMIDEC written")
