import time
import json
import requests
from pathlib import Path

BASE = "http://127.0.0.1:8000"
MULTI_DIR = Path("test_multimodal")

for _ in range(15):
    try:
        r = requests.get(f"{BASE}/api/status", timeout=2)
        if r.status_code == 200:
            break
    except Exception:
        time.sleep(1)

case_dirs = sorted([d for d in MULTI_DIR.iterdir() if d.is_dir()])
print(f"Running Multi-Modal (FLAIR + T1ce + T2w) evaluation on {len(case_dirs)} cases...\n")

records = []
correct_cls = 0
correct_det = 0

for idx, cdir in enumerate(case_dirs, 1):
    flair_f = next(cdir.glob("*_FLAIR.nii.gz"))
    t1ce_f = next(cdir.glob("*_T1ce.nii.gz"))
    t2w_f = next(cdir.glob("*_T2w.nii.gz"))

    with open(flair_f, "rb") as f1, open(t1ce_f, "rb") as f2, open(t2w_f, "rb") as f3:
        files = [
            ("files", (flair_f.name, f1, "application/gzip")),
            ("files", (t1ce_f.name, f2, "application/gzip")),
            ("files", (t2w_f.name, f3, "application/gzip")),
        ]
        res = requests.post(f"{BASE}/api/predict/upload", files=files, timeout=30)

    if res.status_code != 200:
        print(f"[{idx:02d}] FAILED HTTP {res.status_code}: {res.text}")
        continue

    stats = res.json()["stats"]
    det = stats["detection"]
    b3 = stats.get("b3_metrics", {})

    gt_et_vox = b3.get("ET", {}).get("gt_voxels", 0)
    gt_wt_vox = b3.get("WT", {}).get("gt_voxels", 0)
    gt_detected = gt_wt_vox > 50
    gt_cls = (
        "Glioblastoma / High-Grade Glioma"
        if gt_et_vox > 200
        else ("Low-Grade or Infiltrative Glioma" if gt_detected else "Normal / No Lesion")
    )

    ai_detected = det["detected"]
    ai_cls = det["classification"]

    det_match = (ai_detected == gt_detected)
    cls_match = (ai_cls == gt_cls)
    if det_match:
        correct_det += 1
    if cls_match:
        correct_cls += 1

    rec = {
        "case": cdir.name,
        "has_gt": stats.get("has_ground_truth", False),
        "inf_time_sec": stats.get("inference_time_sec"),
        "gt_detected": gt_detected,
        "ai_detected": ai_detected,
        "gt_classification": gt_cls,
        "ai_classification": ai_cls,
        "classification_match": cls_match,
        "et_dice": b3.get("ET", {}).get("dice", 0.0),
        "tc_dice": b3.get("TC", {}).get("dice", 0.0),
        "wt_dice": b3.get("WT", {}).get("dice", 0.0),
        "ai_et_cm3": det["enhancing_volume_cm3"],
        "gt_et_cm3": b3.get("ET", {}).get("gt_volume_cm3", 0.0),
        "ai_wt_cm3": det["total_volume_cm3"],
        "gt_wt_cm3": b3.get("WT", {}).get("gt_volume_cm3", 0.0),
    }
    records.append(rec)

    print(
        f"[{idx:02d}/{len(case_dirs)}] {cdir.name[:44]:<44} | "
        f"ET: {rec['et_dice']*100:5.1f}% | TC: {rec['tc_dice']*100:5.1f}% | WT: {rec['wt_dice']*100:5.1f}% | "
        f"Cls Match: {'YES' if cls_match else 'NO '} ({'HGG' if 'High-Grade' in ai_cls else 'LGG/Inf' if ai_detected else 'Normal'} vs {'HGG' if 'High-Grade' in gt_cls else 'LGG/Inf'})"
    )

with open("test_results_multimodal.json", "w") as f:
    json.dump(records, f, indent=2)

n = len(records)
mean_et = sum(r["et_dice"] for r in records) / max(n, 1)
mean_tc = sum(r["tc_dice"] for r in records) / max(n, 1)
mean_wt = sum(r["wt_dice"] for r in records) / max(n, 1)

print("\n" + "=" * 90)
print(f"Detection Accuracy:      {correct_det}/{n} ({correct_det/max(n,1)*100:.1f}%)")
print(f"Classification Accuracy: {correct_cls}/{n} ({correct_cls/max(n,1)*100:.1f}%)")
print(f"Mean Dice (all {n} cases): ET={mean_et*100:.1f}%, TC={mean_tc*100:.1f}%, WT={mean_wt*100:.1f}%")
print("Saved detailed results to test_results_multimodal.json")
