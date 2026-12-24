# Mars Shot X Brain MRI Assistant - Judge Audit

Overall result: **PASS**

## Checks

- `raw_dataset_root_exists`: PASS
- `raw_dataset_count_5712`: PASS
- `all_split_paths_under_raw_root`: PASS
- `raw_dataset_read_only_source_guard`: PASS
- `model_artifact_present`: PASS
- `class_mapping_present`: PASS
- `disclaimer_compliance`: PASS
- `training_uses_only_train_val`: PASS
- `split_ratio_ok`: PASS
- `no_split_overlap`: PASS
- `overall_pass`: PASS

## Split counts

{
  "train": 3996,
  "val": 855,
  "test": 861
}

## Class balance

{
  "train": {
    "glioma": 924,
    "meningioma": 937,
    "notumor": 1116,
    "pituitary": 1019
  },
  "val": {
    "glioma": 198,
    "meningioma": 200,
    "notumor": 239,
    "pituitary": 218
  },
  "test": {
    "glioma": 199,
    "meningioma": 202,
    "notumor": 240,
    "pituitary": 220
  }
}

## Leakage

{
  "train_val_overlap_count": 0,
  "train_test_overlap_count": 0,
  "val_test_overlap_count": 0,
  "overlap_paths": {
    "train_val": [],
    "train_test": [],
    "val_test": []
  }
}

## Safety note

This audit checks project artifacts only. The assistant is for review support and is not a diagnosis; a radiologist decides.
