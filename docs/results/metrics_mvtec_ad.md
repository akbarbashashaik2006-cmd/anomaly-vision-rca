| Category | Image AUROC | Pixel AUROC | Acc @ threshold | Recall | FPR | Pixel F1 | Defect type acc (held-out) |
|---|---|---|---|---|---|---|---|
| bottle | 1.000 | 0.984 | 1.000 | 1.000 | 0.000 | 0.717 | 0.719 (n=32) |
| cable | 0.985 | 0.982 | 0.921 | 0.894 | 0.034 | 0.630 | 0.787 (n=47) |
| capsule | 0.986 | 0.990 | 0.941 | 0.964 | 0.167 | 0.482 | 0.732 (n=56) |
| carpet | 0.984 | 0.990 | 0.934 | 0.957 | 0.143 | 0.599 | 0.830 (n=47) |
| grid | 0.970 | 0.981 | 0.951 | 0.933 | 0.000 | 0.406 | 0.700 (n=30) |
| hazelnut | 1.000 | 0.988 | 1.000 | 1.000 | 0.000 | 0.637 | 0.944 (n=36) |
| leather | 1.000 | 0.991 | 1.000 | 1.000 | 0.000 | 0.392 | 0.938 (n=48) |
| metal_nut | 0.997 | 0.987 | 0.983 | 0.979 | 0.000 | 0.835 | 0.854 (n=48) |
| pill | 0.951 | 0.981 | 0.942 | 0.959 | 0.154 | 0.743 | 0.644 (n=73) |
| screw | 0.938 | 0.986 | 0.866 | 0.869 | 0.143 | 0.349 | 0.820 (n=61) |
| tile | 1.000 | 0.956 | 0.983 | 0.977 | 0.000 | 0.602 | 0.953 (n=43) |
| toothbrush | 0.925 | 0.988 | 0.905 | 0.933 | 0.167 | 0.586 | - |
| transistor | 0.987 | 0.962 | 0.920 | 0.800 | 0.000 | 0.609 | 0.850 (n=20) |
| wood | 0.985 | 0.937 | 0.902 | 0.871 | 0.000 | 0.417 | 0.871 (n=31) |
| zipper | 0.972 | 0.981 | 0.948 | 0.967 | 0.125 | 0.497 | 0.738 (n=61) |
| **mean** | 0.979 | 0.979 | 0.946 | 0.940 | 0.062 | 0.567 | 0.813 |

Threshold mode: tuned. Acc @ threshold, Recall, FPR and Pixel F1 use held-out test images only (not used for threshold tuning or classifier training); AUROCs use the full test set. Mean defect type acc is the unweighted mean over categories with a classifier.
