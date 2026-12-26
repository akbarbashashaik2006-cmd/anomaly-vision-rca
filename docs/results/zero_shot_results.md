# Zero-shot (any-part) mode - measured accuracy

CLIP ViT-B/16 (OpenAI weights), WinCLIP-style windows + text prompts. No training photos of the product.
Decision threshold 0.092, chosen on the MVTec AD sample only; VisA, MPDD and BTAD are unseen.

| Test set | Products | Images | AUROC (one threshold) | Mean AUROC per product | Accuracy | Recall | False alarms | Defect family match |
|---|---|---|---|---|---|---|---|---|
| MVTec AD (threshold chosen here) | 15 | 300 | 0.691 | 0.748 | 64.3% | 64.0% | 35.3% | 23% (n=95) |
| VisA (unseen) | 12 | 240 | 0.636 | 0.667 | 57.1% | 36.7% | 22.5% | 15% (n=74) |
| MPDD (unseen, metal parts) | 6 | 120 | 0.679 | 0.668 | 61.7% | 31.7% | 8.3% | 20% (n=45) |
| BTAD (unseen) | 3 | 60 | 0.538 | 0.550 | 51.7% | 33.3% | 30.0% | - |

On unseen products (VisA/MPDD/BTAD, 420 images) the zero-shot mode reaches 57% accuracy, catching 34% of defects with 20% false alarms - versus about 80-95% of defects caught by a trained product. Use it to screen, and add the product for reliable results.
