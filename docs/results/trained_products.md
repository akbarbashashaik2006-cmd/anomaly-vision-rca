# Trained products

**36 products** (before: 15, MVTec AD only) - 10,060 normal training photos, 2,056 good + 3,030 defective test photos.

| Dataset | Products | Train normal | Test good | Test defective |
|---|---|---|---|---|
| MVTec AD | 15 | 3,629 | 467 | 1,258 |
| BTAD | 3 | 1,079 | 451 | 290 |
| MPDD | 6 | 888 | 176 | 282 |
| VisA | 12 | 4,464 | 962 | 1,200 |

Accuracy / recall / false alarms: at the decision threshold, on held-out test photos never used for training or tuning. AUROCs: full test set. Sample photos: `docs/sample_images/`.

| Product | Dataset | Train normal | Test good | Test defective | Defect types (count) | Image AUROC | Pixel AUROC | Accuracy | Recall | False alarms | Defect-type acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Glass bottle (`bottle`) | MVTec AD | 209 | 20 | 63 | broken large (20), broken small (22), contamination (21) | 100.0% | 98.4% | 100.0% | 100.0% | 0.0% | 71.9% |
| BTAD product 01 (textured body) (`btad_01`) | BTAD | 340 | 21 | 49 | defective (49) | 99.6% | 97.1% | 94.4% | 92.0% | 0.0% | - |
| BTAD product 02 (surface) (`btad_02`) | BTAD | 339 | 30 | 200 | defective (200) | 87.4% | 95.9% | 82.6% | 87.0% | 46.7% | - |
| BTAD product 03 (surface) (`btad_03`) | BTAD | 400 | 400 | 41 | defective (41) | 100.0% | 99.5% | 99.1% | 90.5% | 0.0% | - |
| Power cable (3-core) (`cable`) | MVTec AD | 224 | 58 | 92 | bent wire (13), cable swap (12), combined (11), cut inner insulation (14), cut outer insulation (10), missing cable (12), missing wire (10), poke insulation (10) | 98.5% | 98.2% | 92.1% | 89.4% | 3.4% | 78.7% |
| Pharma capsule (`capsule`) | MVTec AD | 219 | 23 | 109 | crack (23), faulty imprint (22), poke (21), scratch (23), squeeze (20) | 98.6% | 99.0% | 94.1% | 96.4% | 16.7% | 73.2% |
| Carpet textile (`carpet`) | MVTec AD | 280 | 28 | 89 | color (19), cut (17), hole (17), metal contamination (17), thread (19) | 98.4% | 99.0% | 93.4% | 95.7% | 14.3% | 83.0% |
| Metal mesh grid (`grid`) | MVTec AD | 264 | 21 | 57 | bent (12), broken (12), glue (11), metal contamination (11), thread (11) | 97.0% | 98.1% | 95.1% | 93.3% | 0.0% | 70.0% |
| Hazelnut (`hazelnut`) | MVTec AD | 391 | 40 | 70 | crack (18), cut (17), hole (18), print (17) | 100.0% | 98.8% | 100.0% | 100.0% | 0.0% | 94.4% |
| Leather hide (`leather`) | MVTec AD | 245 | 32 | 92 | color (19), cut (19), fold (17), glue (19), poke (18) | 100.0% | 99.1% | 100.0% | 100.0% | 0.0% | 93.8% |
| Metal nut (`metal_nut`) | MVTec AD | 220 | 22 | 93 | bent (25), color (22), flip (23), scratch (23) | 99.7% | 98.7% | 98.3% | 97.9% | 0.0% | 85.4% |
| Bracket, black (`mpdd_bracket_black`) | MPDD | 289 | 32 | 47 | hole (12), scratches (35) | 82.6% | 96.1% | 65.0% | 45.8% | 6.2% | 87.5% |
| Bracket, brown (`mpdd_bracket_brown`) | MPDD | 185 | 26 | 51 | bend and parts mismatch (17), parts mismatch (34) | 99.5% | 93.9% | 97.4% | 100.0% | 7.7% | 96.2% |
| Bracket, white (`mpdd_bracket_white`) | MPDD | 110 | 30 | 30 | defective painting (13), scratches (17) | 90.0% | 96.2% | 80.6% | 62.5% | 0.0% | 87.5% |
| Metal connector (`mpdd_connector`) | MPDD | 128 | 30 | 14 | parts mismatch (14) | 99.5% | 98.9% | 95.5% | 100.0% | 6.7% | - |
| Metal plate (`mpdd_metal_plate`) | MPDD | 54 | 26 | 71 | major rust (14), scratches (34), total rust (23) | 100.0% | 98.9% | 100.0% | 100.0% | 0.0% | 94.4% |
| Metal tubes (`mpdd_tubes`) | MPDD | 122 | 32 | 69 | anomalous (69) | 89.9% | 99.0% | 74.5% | 62.9% | 0.0% | - |
| Pharma tablet (`pill`) | MVTec AD | 267 | 26 | 141 | color (25), combined (17), contamination (21), crack (26), faulty imprint (19), pill type (9), scratch (24) | 95.1% | 98.1% | 94.2% | 95.9% | 15.4% | 64.4% |
| Machine screw (`screw`) | MVTec AD | 320 | 41 | 119 | manipulated front (24), scratch head (24), scratch neck (25), thread side (23), thread top (23) | 93.8% | 98.6% | 86.6% | 86.9% | 14.3% | 82.0% |
| Ceramic tile (`tile`) | MVTec AD | 230 | 33 | 84 | crack (17), glue strip (18), gray stroke (16), oil (18), rough (15) | 100.0% | 95.6% | 98.3% | 97.7% | 0.0% | 95.3% |
| Toothbrush head (`toothbrush`) | MVTec AD | 60 | 12 | 30 | defective (30) | 92.5% | 98.8% | 90.5% | 93.3% | 16.7% | - |
| Through-hole transistor (`transistor`) | MVTec AD | 213 | 60 | 40 | bent lead (10), cut lead (10), damaged case (10), misplaced (10) | 98.7% | 96.2% | 92.0% | 80.0% | 0.0% | 85.0% |
| Candles (4 per image) (`visa_candle`) | VisA | 390 | 100 | 100 | chunk of wax missing (12), combined (13), damaged corner of packaging (18), different colour spot (15), extra wax in candle (9), foreign particals on candle (12), wax melded out of the candle (12), weird candle wick (9) | 95.4% | 99.1% | 86.3% | 92.3% | 20.0% | 59.6% |
| Green capsules (many) (`visa_capsules`) | VisA | 354 | 60 | 100 | bubble (30), combined (70) | 70.0% | 98.6% | 62.5% | 58.0% | 30.0% | 82.0% |
| Cashew nut (`visa_cashew`) | VisA | 345 | 50 | 100 | burnt (10), combined (10), corner or edge breakage (14), different colour spot (9), middle breakage (6), same colour spot (10), small holes (20), small scratches (15), stuck together (6) | 94.8% | 99.0% | 78.9% | 70.6% | 4.0% | 49.0% |
| Chewing gum (`visa_chewinggum`) | VisA | 345 | 50 | 100 | chunk of gum missing (16), combined (43), corner missing (13), scratches (9), similar colour spot (19) | 98.2% | 98.7% | 96.1% | 94.2% | 0.0% | 63.5% |
| Fryum snack (`visa_fryum`) | VisA | 345 | 50 | 100 | burnt (9), combined (13), corner or edge breakage (8), different colour spot (14), fryum stuck together (20), middle breakage (18), similar colour spot (12), small scratches (6) | 93.2% | 94.2% | 86.8% | 86.3% | 12.0% | 49.0% |
| Macaroni (4, plain background) (`visa_macaroni1`) | VisA | 390 | 100 | 100 | chip around edge and corner (17), combined (20), different colour spot (15), similar colour spot (21), small cracks (11), small scratches (16) | 78.7% | 96.9% | 69.6% | 71.2% | 32.0% | 61.5% |
| Macaroni (4, textured background) (`visa_macaroni2`) | VisA | 390 | 100 | 100 | breakage down the middle (1), color spot similar to the object (23), combined (22), different color spot (12), small chip around edge (19), small cracks (7), small scratches (16) | 69.3% | 93.5% | 61.4% | 70.6% | 48.0% | 43.1% |
| PCB 1 (sensor board) (`visa_pcb1`) | VisA | 390 | 100 | 100 | bent (14), combined (9), melt (46), missing (17), scratch (14) | 89.8% | 99.2% | 83.2% | 86.3% | 20.0% | 68.6% |
| PCB 2 (sensor board) (`visa_pcb2`) | VisA | 390 | 100 | 100 | bent (12), combined (9), melt (48), missing (17), scratch (14) | 88.1% | 97.7% | 84.2% | 82.4% | 14.0% | 64.7% |
| PCB 3 (sensor board) (`visa_pcb3`) | VisA | 390 | 101 | 100 | bent (19), combined (7), melt (38), missing (16), scratch (20) | 91.4% | 97.8% | 80.4% | 64.7% | 3.9% | 56.9% |
| PCB 4 (LED board) (`visa_pcb4`) | VisA | 390 | 101 | 100 | burnt (2), combined (56), damage (7), extra (12), missing (19), scratch (2), wrong place (2) | 97.0% | 98.0% | 91.2% | 92.2% | 9.8% | 51.0% |
| Pipe fryum snack (`visa_pipe_fryum`) | VisA | 345 | 50 | 100 | burnt (15), combined (12), corner and edge breakage (15), different colour spot (10), similar colour spot (20), small scratches (18), stuck together (10) | 99.3% | 99.1% | 93.4% | 90.2% | 0.0% | 94.1% |
| Wood panel (`wood`) | MVTec AD | 247 | 19 | 60 | color (8), combined (11), hole (10), liquid (10), scratch (21) | 98.5% | 93.7% | 90.2% | 87.1% | 0.0% | 87.1% |
| Zipper (`zipper`) | MVTec AD | 240 | 32 | 119 | broken teeth (19), combined (16), fabric border (17), fabric interior (16), rough (17), split teeth (18), squeezed teeth (16) | 97.2% | 98.1% | 94.8% | 96.7% | 12.5% | 73.8% |

Licences: MVTec AD CC BY-NC-SA 4.0 · VisA CC BY 4.0 · MPDD CC BY-NC-SA 4.0 · BTAD CC BY-SA 4.0 (non-commercial use for MVTec AD and MPDD).
