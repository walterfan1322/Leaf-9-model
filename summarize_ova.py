import json
import csv
from pathlib import Path

def main() -> None:
    base = Path("outputs/ova")
    rows = []
    if not base.exists():
        print(f"[ERROR] Not found: {base}")
        return

    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        mpath = d / "metrics.json"
        ppath = d / "per_class.json"

        acc = macro_f1 = micro_f1 = roc_auc_macro = pr_auc_macro = None
        pos_label = ""
        pos_support = ""

        if mpath.exists():
            with open(mpath, "r", encoding="utf-8") as f:
                m = json.load(f)
            acc = m.get("accuracy")
            macro_f1 = m.get("macro_f1")
            micro_f1 = m.get("micro_f1")
            roc_auc_macro = m.get("roc_auc_macro")
            pr_auc_macro = m.get("pr_auc_macro")

        if ppath.exists():
            with open(ppath, "r", encoding="utf-8") as f:
                pc = json.load(f)
            # positive class: non-"Other"
            pos_label_candidates = [k for k in pc.keys() if k != "Other"]
            if pos_label_candidates:
                pos_label = pos_label_candidates[0]
                pos_support = pc.get(pos_label, {}).get("support", "")

        rows.append({
            "focus_label": d.name,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "roc_auc_macro": roc_auc_macro,
            "pr_auc_macro": pr_auc_macro,
            "pos_label": pos_label,
            "pos_support_test": pos_support,
        })

    out = Path("outputs/ova_summary.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved summary to {out}")
    else:
        print("[WARN] No OvA results found to summarize.")

if __name__ == "__main__":
    main()