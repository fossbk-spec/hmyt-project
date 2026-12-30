"""Validate a locally authorized REFUGE development package; never download gated data."""
import argparse, hashlib, json
from pathlib import Path
EXPECTED=("train","val")
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()
def audit(root):
    all_names=set()
    splits={}
    for split in EXPECTED:
        index=root/split/"index.json"
        rows=json.loads(index.read_text(encoding="utf-8")).values()
        counts=[0,0]; hashes=[]
        for row in rows:
            name=row["ImgName"]
            if not isinstance(name,str) or Path(name).name!=name or name in all_names: raise ValueError("Unexpected or duplicate image basename")
            all_names.add(name)
            lab=row["Label"]
            if lab not in (0,1): raise ValueError("Expected binary labels")
            counts[int(lab)]+=1
            path=root/split/"Images_Cropped"/name
            if not path.is_file(): raise FileNotFoundError("Missing authorized crop")
            hashes.append(digest(path))
        if counts!=[360,40]: raise ValueError("Unexpected development split counts")
        splits[split]={"counts":counts,"sha256_index":digest(index),"unique_pixel_file_hashes":len(set(hashes)),"file_hashes":hashes}
    overlap=len(set(splits["train"]["file_hashes"]) & set(splits["val"]["file_hashes"]))
    for r in splits.values(): r.pop("file_hashes")
    return {"splits":splits,"exact_file_hash_overlap":overlap,"not_patient_level_audit":True,
        "note":"Hash audit detects identical file bytes, not identity of patients or transformed duplicates; not proof of original crop provenance."}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError("Choose new output")
    a.out.write_text(json.dumps(audit(a.root),indent=2)+"\n",encoding="utf-8")
