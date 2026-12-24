"""Generate an auditable summary of data, leakage, artifacts, and UX safety."""

from __future__ import annotations

import json
from pathlib import Path

from common import (
    PROJECT_ROOT,
    RAW_DATASET_ROOT,
    SPLIT_DIR,
    class_balance,
    is_relative_to,
    load_split,
    normalized_identity,
)


def source_guard() -> bool:
    make_splits = (PROJECT_ROOT / "src" / "make_splits.py").read_text(
        encoding="utf-8"
    )
    train = (PROJECT_ROOT / "src" / "train.py").read_text(encoding="utf-8")
    forbidden = (".unlink(", ".rename(", ".replace(", ".rmdir(", "shutil.rmtree")
    return (
        "folder.glob" in make_splits
        and not any(token in make_splits for token in forbidden)
        and "test_unseen.csv" not in train
    )


def main() -> None:
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    split_paths = {
        "train": SPLIT_DIR / "train.csv",
        "val": SPLIT_DIR / "val.csv",
        "test": SPLIT_DIR / "test_unseen.csv",
    }
    rows_by_split = {
        name: load_split(path) for name, path in split_paths.items()
    }

    identities = {
        name: {normalized_identity(row["image_path"]) for row in rows}
        for name, rows in rows_by_split.items()
    }
    overlap = {
        "train_val": sorted(identities["train"] & identities["val"]),
        "train_test": sorted(identities["train"] & identities["test"]),
        "val_test": sorted(identities["val"] & identities["test"]),
    }
    all_paths_under_raw_root = all(
        is_relative_to(row["image_path"], RAW_DATASET_ROOT)
        for rows in rows_by_split.values()
        for row in rows
    )
    raw_jpg_count = (
        len(list(RAW_DATASET_ROOT.rglob("*.jpg")))
        if RAW_DATASET_ROOT.is_dir()
        else 0
    )
    balance_by_split = {
        name: class_balance(rows) for name, rows in rows_by_split.items()
    }
    split_ratio_ok = True
    for label in balance_by_split["train"]:
        total = sum(balance[label] for balance in balance_by_split.values())
        expected_train = int(0.70 * total)
        expected_val = int(0.15 * total)
        split_ratio_ok = split_ratio_ok and (
            balance_by_split["train"][label] == expected_train
            and balance_by_split["val"][label] == expected_val
            and balance_by_split["test"][label]
            == total - expected_train - expected_val
        )

    model_artifact = next(
        (
            path
            for path in (
                PROJECT_ROOT / "models" / "best_model.keras",
                PROJECT_ROOT / "models" / "best_model.pt",
            )
            if path.is_file()
        ),
        None,
    )
    class_map = PROJECT_ROOT / "models" / "class_indices.json"
    app_source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    disclaimer_ok = (
        "RADIOLOGIST DECIDES" in app_source
        and "not a diagnosis" in app_source
        and "not for diagnosis" in app_source
    )

    checks = {
        "raw_dataset_root_exists": RAW_DATASET_ROOT.is_dir(),
        "raw_dataset_count_5712": raw_jpg_count == 5712,
        "all_split_paths_under_raw_root": all_paths_under_raw_root,
        "raw_dataset_read_only_source_guard": source_guard(),
        "split_counts": {
            name: len(rows) for name, rows in rows_by_split.items()
        },
        "class_balance": balance_by_split,
        "leakage": {
            "train_val_overlap_count": len(overlap["train_val"]),
            "train_test_overlap_count": len(overlap["train_test"]),
            "val_test_overlap_count": len(overlap["val_test"]),
            "overlap_paths": overlap,
        },
        "model_artifact_present": model_artifact is not None,
        "class_mapping_present": class_map.is_file(),
        "disclaimer_compliance": disclaimer_ok,
        "training_uses_only_train_val": "test_unseen.csv" not in (
            PROJECT_ROOT / "src" / "train.py"
        ).read_text(encoding="utf-8"),
    }
    checks["split_ratio_ok"] = split_ratio_ok
    checks["no_split_overlap"] = not any(
        overlap[key] for key in ("train_val", "train_test", "val_test")
    )
    checks["overall_pass"] = all(
        value
        for key, value in checks.items()
        if key not in ("split_counts", "class_balance", "leakage")
        and isinstance(value, bool)
    )

    audit_payload = {
        "overall_pass": checks["overall_pass"],
        "raw_dataset_root": str(RAW_DATASET_ROOT),
        "checks": checks,
    }
    (reports_dir / "judge_audit.json").write_text(
        json.dumps(audit_payload, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Mars Shot X Brain MRI Assistant - Judge Audit",
        "",
        f"Overall result: **{'PASS' if checks['overall_pass'] else 'FAIL'}**",
        "",
        "## Checks",
        "",
    ]
    for name, value in checks.items():
        if name in ("split_counts", "class_balance", "leakage"):
            continue
        lines.append(f"- `{name}`: {'PASS' if value else 'FAIL'}")
    lines.extend(
        [
            "",
            "## Split counts",
            "",
            json.dumps(checks["split_counts"], indent=2),
            "",
            "## Class balance",
            "",
            json.dumps(checks["class_balance"], indent=2),
            "",
            "## Leakage",
            "",
            json.dumps(checks["leakage"], indent=2),
            "",
            "## Safety note",
            "",
            "This audit checks project artifacts only. The assistant is for review "
            "support and is not a diagnosis; a radiologist decides.",
            "",
        ]
    )
    (reports_dir / "judge_audit.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    print(f"Audit written to: {reports_dir / 'judge_audit.md'}")


if __name__ == "__main__":
    main()
