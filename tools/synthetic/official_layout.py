"""Rebuild a synthetic input tree in the official HF CMR-MULTI layout (TR/VAL/TST splits, per-split xlsx, json, .cache)."""
import sys, shutil, json, pandas as pd
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists(): shutil.rmtree(dst)
shutil.copytree(src, dst)                                   # keeps EMIDEC, MyoPS and the OLD cmr-multi copy
old = dst / "cmr-multi" / "CMR-MULTI"
new = dst / "cmr-multi-dataset" / "CMR-MULTI"
lge = sorted((old / "LGE_MULTI/SAX_TR/image").glob("*.nii.gz")); cine = sorted((old / "CINE_MULTI/SAX_TR/image").glob("*.nii.gz"))
def put(seq, files, split, prefix, with_anno=True):
    rows = []
    for k, f in enumerate(files, 1):
        nm = f"{prefix}_SAX_{k:03d}.nii.gz"
        for sub in (["image", "anno"] if with_anno else ["image"]):
            d = new / f"{seq}_MULTI/SAX_{split}/{sub}"; d.mkdir(parents=True, exist_ok=True)
            shutil.copy(f.parent.parent / sub / f.name, d / nm)
        rows.append({"编号" if seq == "LGE" else "patient_id": k, "image_path": f"{seq}_MULTI/SAX_{split}/image/{nm}",
                     "anno_path": f"{seq}_MULTI/SAX_{split}/anno/{nm}", **({"Scar_Quality": 10.0 * k} if seq == "LGE" else {"LVEF": 50 + k})})
    return pd.DataFrame(rows)
xl = {"dataset_lge.xlsx": put("LGE", lge[:7], "TR", "LGE"), "dataset_lge_valid.xlsx": put("LGE", lge[7:], "VAL", "LGE")}
put("LGE", lge[:1], "TST", "LGE", with_anno=False)
for n, df in xl.items():
    with pd.ExcelWriter(new / "LGE_MULTI" / n) as w: df.to_excel(w, sheet_name="SAX", index=False)
xc = {"dataset_train.xlsx": put("CINE", cine[:9], "TR", "CINE"), "dataset_valid.xlsx": put("CINE", cine[9:], "VAL", "CINE"),
      "dataset_test.xlsx": put("CINE", cine[:1], "TST", "CINE", with_anno=False)}
for n, df in xc.items():
    with pd.ExcelWriter(new / "CINE_MULTI" / n) as w: df.to_excel(w, sheet_name="SAX", index=False)
(new / "CINE_MULTI/sax_slice_info.json").write_text(json.dumps({"CINE_SAX_001": [2, 9]}))
(new / ".cache/huggingface/download/LGE_MULTI/SAX_TR/image").mkdir(parents=True)
(new / ".cache/huggingface/download/LGE_MULTI/SAX_TR/image/LGE_SAX_001.nii.gz.metadata").write_text("x")
(new / "README.md").write_text("card"); (new / ".gitattributes").write_text("*.nii.gz filter=lfs")
print("official layout at", new)
