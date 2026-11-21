import pandas as pd
from src.evaluate import corrected_paired_test

runs = pd.read_csv("results/runs.csv")
folds = [c for c in runs.columns if c.startswith("fold_")]
print(runs[["imputer", "mean", "std"]])
print()

baseline = runs.loc[0, folds].astype(float)
for i in [1, 2, 3]:
    other = runs.loc[i, folds].astype(float)
    res = corrected_paired_test(baseline, other, test_train_ratio=1 / 4)
    print(f"median vs {runs.loc[i, 'imputer']}: {res}")