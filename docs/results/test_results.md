# End-to-end test on held-out images

Held-out = never used for training, threshold tuning or the seeded history. Product auto-detect picks among all 36 trained products.

## By dataset

| Dataset | Products | Images | Product auto-detect | Normal correctly passed | Defects detected | Defect type correct | All 6 agents OK |
|---|---|---|---|---|---|---|---|
| MVTec AD | 15 | 264 | 264/264 (100%) | 44/45 (98%) | 206/219 (94%) | 170/203 (84%) | 264/264 |
| BTAD | 3 | 18 | 18/18 (100%) | 9/9 (100%) | 7/9 (78%) | 0/0 (0%) | 18/18 |
| MPDD | 6 | 51 | 51/51 (100%) | 18/18 (100%) | 33/33 (100%) | 23/27 (85%) | 51/51 |
| VisA | 12 | 249 | 249/249 (100%) | 31/36 (86%) | 178/213 (84%) | 114/178 (64%) | 249/249 |

## By product

| Category | Images | Product auto-detect | Normal correctly passed | Defects detected | Defect type correct | All 6 agents OK |
|---|---|---|---|---|---|---|
| bottle | 12 | 12/12 | 3/3 | 9/9 | 7/9 | 12/12 |
| btad_01 | 6 | 6/6 | 3/3 | 2/3 | - | 6/6 |
| btad_02 | 6 | 6/6 | 3/3 | 3/3 | - | 6/6 |
| btad_03 | 6 | 6/6 | 3/3 | 2/3 | - | 6/6 |
| cable | 27 | 27/27 | 3/3 | 22/24 | 20/22 | 27/27 |
| capsule | 18 | 18/18 | 2/3 | 15/15 | 12/15 | 18/18 |
| carpet | 18 | 18/18 | 3/3 | 15/15 | 12/15 | 18/18 |
| grid | 18 | 18/18 | 3/3 | 15/15 | 12/15 | 18/18 |
| hazelnut | 15 | 15/15 | 3/3 | 12/12 | 11/12 | 15/15 |
| leather | 18 | 18/18 | 3/3 | 15/15 | 13/15 | 18/18 |
| metal_nut | 15 | 15/15 | 3/3 | 12/12 | 11/12 | 15/15 |
| mpdd_bracket_black | 9 | 9/9 | 3/3 | 6/6 | 4/6 | 9/9 |
| mpdd_bracket_brown | 9 | 9/9 | 3/3 | 6/6 | 6/6 | 9/9 |
| mpdd_bracket_white | 9 | 9/9 | 3/3 | 6/6 | 6/6 | 9/9 |
| mpdd_connector | 6 | 6/6 | 3/3 | 3/3 | - | 6/6 |
| mpdd_metal_plate | 12 | 12/12 | 3/3 | 9/9 | 7/9 | 12/12 |
| mpdd_tubes | 6 | 6/6 | 3/3 | 3/3 | - | 6/6 |
| pill | 24 | 24/24 | 3/3 | 19/21 | 13/19 | 24/24 |
| screw | 18 | 18/18 | 3/3 | 11/15 | 11/11 | 18/18 |
| tile | 18 | 18/18 | 3/3 | 14/15 | 13/14 | 18/18 |
| toothbrush | 6 | 6/6 | 3/3 | 3/3 | - | 6/6 |
| transistor | 15 | 15/15 | 3/3 | 11/12 | 11/11 | 15/15 |
| visa_candle | 27 | 27/27 | 3/3 | 22/24 | 15/22 | 27/27 |
| visa_capsules | 9 | 9/9 | 2/3 | 3/6 | 2/3 | 9/9 |
| visa_cashew | 30 | 30/30 | 3/3 | 21/27 | 10/21 | 30/30 |
| visa_chewinggum | 18 | 18/18 | 3/3 | 13/15 | 8/13 | 18/18 |
| visa_fryum | 27 | 27/27 | 3/3 | 24/24 | 15/24 | 27/27 |
| visa_macaroni1 | 21 | 21/21 | 3/3 | 10/18 | 6/10 | 21/21 |
| visa_macaroni2 | 21 | 21/21 | 1/3 | 12/18 | 5/12 | 21/21 |
| visa_pcb1 | 18 | 18/18 | 3/3 | 15/15 | 11/15 | 18/18 |
| visa_pcb2 | 18 | 18/18 | 1/3 | 13/15 | 8/13 | 18/18 |
| visa_pcb3 | 18 | 18/18 | 3/3 | 11/15 | 7/11 | 18/18 |
| visa_pcb4 | 18 | 18/18 | 3/3 | 14/15 | 8/14 | 18/18 |
| visa_pipe_fryum | 24 | 24/24 | 3/3 | 20/21 | 19/20 | 24/24 |
| wood | 18 | 18/18 | 3/3 | 13/15 | 12/13 | 18/18 |
| zipper | 24 | 24/24 | 3/3 | 20/21 | 12/20 | 24/24 |
| **total** | 582 | 582/582 (100%) | 102/108 (94%) | 424/474 (89%) | 307/408 (75%) | 582/582 |

Mean time per image (all six agents, cuda): 278 ms (median 284 ms).

## Per-image results

| Category | Image | Truth | Score | Verdict | Predicted type | Top root cause | Confidence |
|---|---|---|---|---|---|---|---|
| bottle | 003.png | good | 0.25 | pass | - | - | 95% |
| bottle | 004.png | good | 0.24 | pass | - | - | 96% |
| bottle | 005.png | good | 0.32 | pass | - | - | 90% |
| bottle | 000.png | broken_large | 0.79 | DEFECT | broken_large | Residual thermal stress (inadequate annealing / cooling) | 78% |
| bottle | 012.png | broken_large | 0.82 | DEFECT | broken_small | Mechanical impact during handling or conveying | 91% |
| bottle | 007.png | broken_large | 0.79 | DEFECT | broken_large | Residual thermal stress (inadequate annealing / cooling) | 84% |
| bottle | 001.png | broken_small | 0.77 | DEFECT | broken_large | Mechanical impact during handling or conveying | 66% |
| bottle | 010.png | broken_small | 0.79 | DEFECT | broken_small | Mechanical impact during handling or conveying | 84% |
| bottle | 011.png | broken_small | 0.74 | DEFECT | broken_small | Mechanical impact during handling or conveying | 87% |
| bottle | 016.png | contamination | 0.59 | DEFECT | contamination | Airborne particles or fibres in the production area | 75% |
| bottle | 018.png | contamination | 0.87 | DEFECT | contamination | Airborne particles or fibres in the production area | 76% |
| bottle | 012.png | contamination | 0.59 | DEFECT | contamination | Airborne particles or fibres in the production area | 81% |
| btad_01 | 0010.jpg | good | 0.28 | pass | - | - | 93% |
| btad_01 | 0003.jpg | good | 0.28 | pass | - | - | 93% |
| btad_01 | 0004.jpg | good | 0.27 | pass | - | - | 94% |
| btad_01 | 0026.jpg | defective | 0.87 | DEFECT | defective | Handling or transport damage | 79% |
| btad_01 | 0031.jpg | defective | 0.35 | pass | - | - | 85% |
| btad_01 | 0008.jpg | defective | 0.86 | DEFECT | defective | Handling or transport damage | 79% |
| btad_02 | 0017.jpg | good | 0.35 | pass | - | - | 86% |
| btad_02 | 0012.jpg | good | 0.43 | pass | - | - | 70% |
| btad_02 | 0010.jpg | good | 0.49 | pass | - | - | 52% |
| btad_02 | 0196.jpg | defective | 0.73 | DEFECT | defective | Forming / moulding process variation | 76% |
| btad_02 | 0164.jpg | defective | 0.50 | DEFECT | defective | Forming / moulding process variation | 47% |
| btad_02 | 0011.jpg | defective | 0.72 | DEFECT | defective | Forming / moulding process variation | 75% |
| btad_03 | 0275.jpg | good | 0.29 | pass | - | - | 93% |
| btad_03 | 0074.jpg | good | 0.27 | pass | - | - | 94% |
| btad_03 | 0136.jpg | good | 0.22 | pass | - | - | 97% |
| btad_03 | 0000.jpg | defective | 0.58 | DEFECT | defective | Handling or transport damage | 62% |
| btad_03 | 0022.jpg | defective | 0.56 | DEFECT | defective | Forming / moulding process variation | 57% |
| btad_03 | 0036.jpg | defective | 0.46 | pass | - | - | 62% |
| cable | 004.png | good | 0.41 | pass | - | - | 74% |
| cable | 021.png | good | 0.40 | pass | - | - | 78% |
| cable | 037.png | good | 0.40 | pass | - | - | 77% |
| cable | 000.png | bent_wire | 0.64 | DEFECT | bent_wire | Excessive clamping, crimping or forming force | 75% |
| cable | 003.png | bent_wire | 0.63 | DEFECT | bent_wire | Excessive clamping, crimping or forming force | 82% |
| cable | 006.png | bent_wire | 0.69 | DEFECT | bent_wire | Excessive clamping, crimping or forming force | 88% |
| cable | 006.png | cable_swap | 0.45 | pass | - | - | 63% |
| cable | 001.png | cable_swap | 0.51 | DEFECT | cable_swap | Wrong component or orientation from the feeder | 67% |
| cable | 003.png | cable_swap | 0.50 | DEFECT | cable_swap | Wrong component or orientation from the feeder | 64% |
| cable | 009.png | combined | 0.56 | DEFECT | cut_inner_insulation | Cutting blade misaligned or mis-timed | 77% |
| cable | 007.png | combined | 0.62 | DEFECT | combined | Process out of control (several parameters drifting) | 78% |
| cable | 010.png | combined | 0.68 | DEFECT | missing_cable | Pick-and-place / insertion offset | 86% |
| cable | 004.png | cut_inner_insulation | 0.62 | DEFECT | cut_inner_insulation | Cutting blade misaligned or mis-timed | 73% |
| cable | 011.png | cut_inner_insulation | 0.62 | DEFECT | cut_inner_insulation | Cutting blade misaligned or mis-timed | 71% |
| cable | 012.png | cut_inner_insulation | 0.58 | DEFECT | cut_inner_insulation | Cutting blade misaligned or mis-timed | 79% |
| cable | 009.png | cut_outer_insulation | 0.57 | DEFECT | cut_outer_insulation | Cutting blade misaligned or mis-timed | 77% |
| cable | 000.png | cut_outer_insulation | 0.61 | DEFECT | cut_outer_insulation | Cutting blade misaligned or mis-timed | 67% |
| cable | 005.png | cut_outer_insulation | 0.60 | DEFECT | cut_outer_insulation | Cutting blade misaligned or mis-timed | 67% |
| cable | 004.png | missing_cable | 0.66 | DEFECT | missing_cable | Pick-and-place / insertion offset | 85% |
| cable | 006.png | missing_cable | 0.69 | DEFECT | missing_cable | Pick-and-place / insertion offset | 87% |
| cable | 002.png | missing_cable | 0.68 | DEFECT | missing_cable | Pick-and-place / insertion offset | 86% |
| cable | 000.png | missing_wire | 0.53 | DEFECT | missing_wire | Wrong component or orientation from the feeder | 70% |
| cable | 009.png | missing_wire | 0.63 | DEFECT | missing_wire | Wrong component or orientation from the feeder | 69% |
| cable | 008.png | missing_wire | 0.57 | DEFECT | missing_wire | Wrong component or orientation from the feeder | 79% |
| cable | 008.png | poke_insulation | 0.56 | DEFECT | poke_insulation | Sharp protrusion on fixture, conveyor or tool | 75% |
| cable | 003.png | poke_insulation | 0.44 | pass | - | - | 67% |
| cable | 000.png | poke_insulation | 0.53 | DEFECT | poke_insulation | Sharp protrusion on fixture, conveyor or tool | 59% |
| capsule | 010.png | good | 0.50 | DEFECT | crack | Thermal shock or uneven cooling | 58% |
| capsule | 003.png | good | 0.34 | pass | - | - | 87% |
| capsule | 004.png | good | 0.41 | pass | - | - | 75% |
| capsule | 008.png | crack | 0.56 | DEFECT | faulty_imprint | Ink supply / viscosity problem | 63% |
| capsule | 000.png | crack | 0.58 | DEFECT | crack | Thermal shock or uneven cooling | 73% |
| capsule | 012.png | crack | 0.71 | DEFECT | crack | Thermal shock or uneven cooling | 72% |
| capsule | 005.png | faulty_imprint | 0.75 | DEFECT | faulty_imprint | Ink supply / viscosity problem | 80% |
| capsule | 018.png | faulty_imprint | 0.51 | DEFECT | faulty_imprint | Ink supply / viscosity problem | 72% |
| capsule | 001.png | faulty_imprint | 0.56 | DEFECT | faulty_imprint | Ink supply / viscosity problem | 78% |
| capsule | 009.png | poke | 0.58 | DEFECT | crack | Thermal shock or uneven cooling | 70% |
| capsule | 018.png | poke | 0.57 | DEFECT | poke | Sharp protrusion on fixture, conveyor or tool | 57% |
| capsule | 016.png | poke | 0.70 | DEFECT | poke | Sharp protrusion on fixture, conveyor or tool | 68% |
| capsule | 010.png | scratch | 0.63 | DEFECT | scratch | Contact with worn guide rail, fixture or conveyor edge | 82% |
| capsule | 013.png | scratch | 0.53 | DEFECT | poke | Sharp protrusion on fixture, conveyor or tool | 53% |
| capsule | 008.png | scratch | 0.73 | DEFECT | scratch | Contact with worn guide rail, fixture or conveyor edge | 87% |
| capsule | 019.png | squeeze | 0.72 | DEFECT | squeeze | Excessive clamping, crimping or forming force | 66% |
| capsule | 013.png | squeeze | 0.80 | DEFECT | squeeze | Feeder / transfer jam or mis-feed | 78% |
| capsule | 007.png | squeeze | 0.88 | DEFECT | squeeze | Excessive clamping, crimping or forming force | 89% |
| carpet | 016.png | good | 0.33 | pass | - | - | 89% |
| carpet | 012.png | good | 0.43 | pass | - | - | 70% |
| carpet | 010.png | good | 0.31 | pass | - | - | 90% |
| carpet | 005.png | color | 0.59 | DEFECT | color | Local overheating / burn in drying or curing | 81% |
| carpet | 017.png | color | 0.60 | DEFECT | color | Local overheating / burn in drying or curing | 64% |
| carpet | 016.png | color | 0.63 | DEFECT | color | Local overheating / burn in drying or curing | 68% |
| carpet | 011.png | cut | 0.80 | DEFECT | thread | Airborne particles or fibres in the production area | 72% |
| carpet | 001.png | cut | 0.77 | DEFECT | cut | Cutting blade misaligned or mis-timed | 88% |
| carpet | 000.png | cut | 0.83 | DEFECT | cut | Cutting blade misaligned or mis-timed | 75% |
| carpet | 016.png | hole | 0.76 | DEFECT | hole | Sharp protrusion on fixture, conveyor or tool | 60% |
| carpet | 000.png | hole | 0.73 | DEFECT | hole | Sharp protrusion on fixture, conveyor or tool | 64% |
| carpet | 012.png | hole | 0.81 | DEFECT | cut | Cutting blade misaligned or mis-timed | 85% |
| carpet | 013.png | metal_contamination | 0.79 | DEFECT | metal_contamination | Airborne particles or fibres in the production area | 58% |
| carpet | 009.png | metal_contamination | 0.74 | DEFECT | metal_contamination | Airborne particles or fibres in the production area | 77% |
| carpet | 016.png | metal_contamination | 0.78 | DEFECT | metal_contamination | Airborne particles or fibres in the production area | 78% |
| carpet | 006.png | thread | 0.79 | DEFECT | thread | Airborne particles or fibres in the production area | 78% |
| carpet | 011.png | thread | 0.81 | DEFECT | thread | Wear particles from machinery (metal/plastic shedding) | 77% |
| carpet | 002.png | thread | 0.78 | DEFECT | metal_contamination | Airborne particles or fibres in the production area | 56% |
| grid | 010.png | good | 0.36 | pass | - | - | 84% |
| grid | 003.png | good | 0.45 | pass | - | - | 63% |
| grid | 004.png | good | 0.46 | pass | - | - | 61% |
| grid | 000.png | bent | 0.52 | DEFECT | broken | Mechanical impact during handling or conveying | 52% |
| grid | 003.png | bent | 0.73 | DEFECT | broken | Mechanical impact during handling or conveying | 76% |
| grid | 006.png | bent | 0.65 | DEFECT | bent | Excessive clamping, crimping or forming force | 67% |
| grid | 006.png | broken | 0.66 | DEFECT | broken | Mechanical impact during handling or conveying | 85% |
| grid | 001.png | broken | 0.78 | DEFECT | broken | Mechanical impact during handling or conveying | 75% |
| grid | 003.png | broken | 0.73 | DEFECT | broken | Mechanical impact during handling or conveying | 73% |
| grid | 009.png | glue | 0.64 | DEFECT | glue | Glue dispenser over-dosing or dripping | 86% |
| grid | 007.png | glue | 0.51 | DEFECT | glue | Glue dispenser over-dosing or dripping | 70% |
| grid | 010.png | glue | 0.63 | DEFECT | glue | Glue dispenser over-dosing or dripping | 83% |
| grid | 004.png | metal_contamination | 0.64 | DEFECT | metal_contamination | Airborne particles or fibres in the production area | 78% |
| grid | 009.png | metal_contamination | 0.52 | DEFECT | metal_contamination | Airborne particles or fibres in the production area | 47% |
| grid | 010.png | metal_contamination | 0.59 | DEFECT | metal_contamination | Airborne particles or fibres in the production area | 72% |
| grid | 007.png | thread | 0.56 | DEFECT | thread | Wear particles from machinery (metal/plastic shedding) | 68% |
| grid | 010.png | thread | 0.62 | DEFECT | thread | Wear particles from machinery (metal/plastic shedding) | 66% |
| grid | 000.png | thread | 0.64 | DEFECT | metal_contamination | Airborne particles or fibres in the production area | 59% |
| hazelnut | 025.png | good | 0.36 | pass | - | - | 84% |
| hazelnut | 034.png | good | 0.35 | pass | - | - | 85% |
| hazelnut | 024.png | good | 0.40 | pass | - | - | 76% |
| hazelnut | 013.png | crack | 0.59 | DEFECT | crack | Thermal shock or uneven cooling | 72% |
| hazelnut | 014.png | crack | 0.58 | DEFECT | hole | Sharp protrusion on fixture, conveyor or tool | 60% |
| hazelnut | 011.png | crack | 0.66 | DEFECT | crack | Thermal shock or uneven cooling | 81% |
| hazelnut | 011.png | cut | 0.65 | DEFECT | cut | Cutting blade misaligned or mis-timed | 87% |
| hazelnut | 001.png | cut | 0.55 | DEFECT | cut | Cutting blade misaligned or mis-timed | 66% |
| hazelnut | 000.png | cut | 0.62 | DEFECT | cut | Cutting blade misaligned or mis-timed | 82% |
| hazelnut | 017.png | hole | 0.65 | DEFECT | hole | Sharp protrusion on fixture, conveyor or tool | 86% |
| hazelnut | 010.png | hole | 0.73 | DEFECT | hole | Sharp protrusion on fixture, conveyor or tool | 85% |
| hazelnut | 000.png | hole | 0.67 | DEFECT | hole | Sharp protrusion on fixture, conveyor or tool | 86% |
| hazelnut | 014.png | print | 0.64 | DEFECT | print | Ink supply / viscosity problem | 86% |
| hazelnut | 002.png | print | 0.73 | DEFECT | print | Ink supply / viscosity problem | 89% |
| hazelnut | 009.png | print | 0.54 | DEFECT | print | Ink supply / viscosity problem | 75% |
| leather | 025.png | good | 0.31 | pass | - | - | 90% |
| leather | 012.png | good | 0.31 | pass | - | - | 91% |
| leather | 010.png | good | 0.29 | pass | - | - | 92% |
| leather | 005.png | color | 0.70 | DEFECT | color | Local overheating / burn in drying or curing | 86% |
| leather | 017.png | color | 0.73 | DEFECT | color | Local overheating / burn in drying or curing | 87% |
| leather | 016.png | color | 0.72 | DEFECT | color | Local overheating / burn in drying or curing | 89% |
| leather | 012.png | cut | 0.80 | DEFECT | cut | Cutting blade misaligned or mis-timed | 79% |
| leather | 001.png | cut | 0.81 | DEFECT | cut | Cutting blade misaligned or mis-timed | 71% |
| leather | 000.png | cut | 0.84 | DEFECT | poke | Sharp protrusion on fixture, conveyor or tool | 87% |
| leather | 001.png | fold | 0.70 | DEFECT | fold | Excessive clamping, crimping or forming force | 89% |
| leather | 005.png | fold | 0.80 | DEFECT | fold | Excessive clamping, crimping or forming force | 78% |
| leather | 010.png | fold | 0.65 | DEFECT | fold | Excessive clamping, crimping or forming force | 86% |
| leather | 015.png | glue | 0.92 | DEFECT | glue | Glue dispenser over-dosing or dripping | 95% |
| leather | 010.png | glue | 0.56 | DEFECT | color | Local overheating / burn in drying or curing | 53% |
| leather | 002.png | glue | 0.89 | DEFECT | glue | Glue dispenser over-dosing or dripping | 95% |
| leather | 011.png | poke | 0.84 | DEFECT | poke | Sharp protrusion on fixture, conveyor or tool | 91% |
| leather | 013.png | poke | 0.85 | DEFECT | poke | Sharp protrusion on fixture, conveyor or tool | 91% |
| leather | 003.png | poke | 0.84 | DEFECT | poke | Sharp protrusion on fixture, conveyor or tool | 91% |
| metal_nut | 003.png | good | 0.39 | pass | - | - | 80% |
| metal_nut | 004.png | good | 0.39 | pass | - | - | 79% |
| metal_nut | 005.png | good | 0.47 | pass | - | - | 59% |
| metal_nut | 008.png | bent | 0.62 | DEFECT | bent | Feeder / transfer jam or mis-feed | 60% |
| metal_nut | 000.png | bent | 0.64 | DEFECT | bent | Feeder / transfer jam or mis-feed | 78% |
| metal_nut | 020.png | bent | 0.69 | DEFECT | bent | Feeder / transfer jam or mis-feed | 83% |
| metal_nut | 005.png | color | 0.54 | DEFECT | color | Local overheating / burn in drying or curing | 70% |
| metal_nut | 018.png | color | 0.53 | DEFECT | color | Local overheating / burn in drying or curing | 72% |
| metal_nut | 001.png | color | 0.56 | DEFECT | color | Local overheating / burn in drying or curing | 72% |
| metal_nut | 002.png | flip | 0.65 | DEFECT | flip | Wrong component or orientation from the feeder | 87% |
| metal_nut | 009.png | flip | 0.69 | DEFECT | flip | Wrong component or orientation from the feeder | 89% |
| metal_nut | 019.png | flip | 0.69 | DEFECT | flip | Wrong component or orientation from the feeder | 89% |
| metal_nut | 010.png | scratch | 0.60 | DEFECT | scratch | Contact with worn guide rail, fixture or conveyor edge | 72% |
| metal_nut | 013.png | scratch | 0.65 | DEFECT | scratch | Contact with worn guide rail, fixture or conveyor edge | 79% |
| metal_nut | 008.png | scratch | 0.69 | DEFECT | bent | Feeder / transfer jam or mis-feed | 81% |
| mpdd_bracket_black | 025.jpg | good | 0.48 | pass | - | - | 57% |
| mpdd_bracket_black | 012.jpg | good | 0.49 | pass | - | - | 53% |
| mpdd_bracket_black | 010.jpg | good | 0.44 | pass | - | - | 66% |
| mpdd_bracket_black | 000.jpg | hole | 0.63 | DEFECT | hole | Sharp protrusion on fixture, conveyor or tool | 74% |
| mpdd_bracket_black | 003.jpg | hole | 0.57 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 71% |
| mpdd_bracket_black | 006.jpg | hole | 0.61 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 74% |
| mpdd_bracket_black | 032.jpg | scratches | 0.52 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 69% |
| mpdd_bracket_black | 023.jpg | scratches | 0.51 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 69% |
| mpdd_bracket_black | 008.jpg | scratches | 0.61 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 59% |
| mpdd_bracket_brown | 010.jpg | good | 0.41 | pass | - | - | 74% |
| mpdd_bracket_brown | 003.jpg | good | 0.48 | pass | - | - | 55% |
| mpdd_bracket_brown | 004.jpg | good | 0.48 | pass | - | - | 56% |
| mpdd_bracket_brown | 016.jpg | bend_and_parts_mismatch | 0.61 | DEFECT | bend_and_parts_mismatch | Excessive clamping, crimping or forming force | 73% |
| mpdd_bracket_brown | 012.jpg | bend_and_parts_mismatch | 0.65 | DEFECT | bend_and_parts_mismatch | Excessive clamping, crimping or forming force | 75% |
| mpdd_bracket_brown | 013.jpg | bend_and_parts_mismatch | 0.67 | DEFECT | bend_and_parts_mismatch | Excessive clamping, crimping or forming force | 76% |
| mpdd_bracket_brown | 030.jpg | parts_mismatch | 0.63 | DEFECT | parts_mismatch | Wrong component or orientation from the feeder | 74% |
| mpdd_bracket_brown | 020.jpg | parts_mismatch | 0.61 | DEFECT | parts_mismatch | Wrong component or orientation from the feeder | 74% |
| mpdd_bracket_brown | 028.jpg | parts_mismatch | 0.57 | DEFECT | parts_mismatch | Wrong component or orientation from the feeder | 70% |
| mpdd_bracket_white | 017.jpg | good | 0.39 | pass | - | - | 78% |
| mpdd_bracket_white | 012.jpg | good | 0.39 | pass | - | - | 80% |
| mpdd_bracket_white | 010.jpg | good | 0.36 | pass | - | - | 84% |
| mpdd_bracket_white | 000.jpg | defective_painting | 0.67 | DEFECT | defective_painting | Local overheating / burn in drying or curing | 76% |
| mpdd_bracket_white | 003.jpg | defective_painting | 0.56 | DEFECT | defective_painting | Local overheating / burn in drying or curing | 69% |
| mpdd_bracket_white | 006.jpg | defective_painting | 0.60 | DEFECT | defective_painting | Local overheating / burn in drying or curing | 76% |
| mpdd_bracket_white | 006.jpg | scratches | 0.51 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 67% |
| mpdd_bracket_white | 007.jpg | scratches | 0.64 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 77% |
| mpdd_bracket_white | 009.jpg | scratches | 0.59 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 76% |
| mpdd_connector | 017.jpg | good | 0.38 | pass | - | - | 81% |
| mpdd_connector | 012.jpg | good | 0.33 | pass | - | - | 89% |
| mpdd_connector | 010.jpg | good | 0.39 | pass | - | - | 79% |
| mpdd_connector | 010.jpg | parts_mismatch | 0.59 | DEFECT | defective | Forming / moulding process variation | 63% |
| mpdd_connector | 011.jpg | parts_mismatch | 0.56 | DEFECT | defective | Forming / moulding process variation | 58% |
| mpdd_connector | 006.jpg | parts_mismatch | 0.55 | DEFECT | defective | Forming / moulding process variation | 59% |
| mpdd_metal_plate | 010.jpg | good | 0.40 | pass | - | - | 77% |
| mpdd_metal_plate | 003.jpg | good | 0.44 | pass | - | - | 68% |
| mpdd_metal_plate | 004.jpg | good | 0.36 | pass | - | - | 84% |
| mpdd_metal_plate | 010.jpg | major_rust | 0.62 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 70% |
| mpdd_metal_plate | 011.jpg | major_rust | 0.56 | DEFECT | total_rust | Moisture or condensation during storage / service | 67% |
| mpdd_metal_plate | 006.jpg | major_rust | 0.58 | DEFECT | major_rust | Moisture or condensation during storage / service | 76% |
| mpdd_metal_plate | 030.jpg | scratches | 0.58 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 76% |
| mpdd_metal_plate | 020.jpg | scratches | 0.58 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 71% |
| mpdd_metal_plate | 028.jpg | scratches | 0.60 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 72% |
| mpdd_metal_plate | 002.jpg | total_rust | 0.59 | DEFECT | total_rust | Moisture or condensation during storage / service | 77% |
| mpdd_metal_plate | 009.jpg | total_rust | 0.57 | DEFECT | total_rust | Moisture or condensation during storage / service | 76% |
| mpdd_metal_plate | 022.jpg | total_rust | 0.60 | DEFECT | total_rust | Moisture or condensation during storage / service | 78% |
| mpdd_tubes | 025.jpg | good | 0.44 | pass | - | - | 66% |
| mpdd_tubes | 012.jpg | good | 0.37 | pass | - | - | 83% |
| mpdd_tubes | 010.jpg | good | 0.37 | pass | - | - | 83% |
| mpdd_tubes | 000.jpg | anomalous | 0.63 | DEFECT | defective | Forming / moulding process variation | 68% |
| mpdd_tubes | 006.jpg | anomalous | 0.55 | DEFECT | defective | Forming / moulding process variation | 57% |
| mpdd_tubes | 022.jpg | anomalous | 0.51 | DEFECT | defective | Forming / moulding process variation | 49% |
| pill | 010.png | good | 0.45 | pass | - | - | 65% |
| pill | 003.png | good | 0.46 | pass | - | - | 61% |
| pill | 004.png | good | 0.39 | pass | - | - | 79% |
| pill | 008.png | color | 0.56 | DEFECT | color | Local overheating / burn in drying or curing | 73% |
| pill | 000.png | color | 0.41 | pass | - | - | 74% |
| pill | 020.png | color | 0.63 | DEFECT | color | Local overheating / burn in drying or curing | 77% |
| pill | 016.png | combined | 0.70 | DEFECT | contamination | Wear particles from machinery (metal/plastic shedding) | 75% |
| pill | 001.png | combined | 0.64 | DEFECT | crack | Thermal shock or uneven cooling | 76% |
| pill | 009.png | combined | 0.69 | DEFECT | color | Local overheating / burn in drying or curing | 82% |
| pill | 016.png | contamination | 0.69 | DEFECT | crack | Thermal shock or uneven cooling | 60% |
| pill | 018.png | contamination | 0.63 | DEFECT | contamination | Wear particles from machinery (metal/plastic shedding) | 75% |
| pill | 012.png | contamination | 0.62 | DEFECT | contamination | Airborne particles or fibres in the production area | 50% |
| pill | 003.png | crack | 0.52 | DEFECT | crack | Thermal shock or uneven cooling | 53% |
| pill | 008.png | crack | 0.66 | DEFECT | crack | Thermal shock or uneven cooling | 77% |
| pill | 006.png | crack | 0.62 | DEFECT | crack | Thermal shock or uneven cooling | 75% |
| pill | 008.png | faulty_imprint | 0.59 | DEFECT | faulty_imprint | Print head registration / alignment | 61% |
| pill | 012.png | faulty_imprint | 0.54 | DEFECT | scratch | Contact with worn guide rail, fixture or conveyor edge | 46% |
| pill | 006.png | faulty_imprint | 0.57 | DEFECT | faulty_imprint | Print head registration / alignment | 63% |
| pill | 001.png | pill_type | 0.71 | DEFECT | pill_type | Wrong component or orientation from the feeder | 80% |
| pill | 005.png | pill_type | 0.67 | DEFECT | pill_type | Wrong component or orientation from the feeder | 77% |
| pill | 000.png | pill_type | 0.70 | DEFECT | pill_type | Wrong component or orientation from the feeder | 78% |
| pill | 021.png | scratch | 0.71 | DEFECT | combined | Process out of control (several parameters drifting) | 65% |
| pill | 005.png | scratch | 0.49 | pass | - | - | 52% |
| pill | 000.png | scratch | 0.64 | DEFECT | scratch | Contact with worn guide rail, fixture or conveyor edge | 65% |
| screw | 028.png | good | 0.40 | pass | - | - | 77% |
| screw | 027.png | good | 0.42 | pass | - | - | 72% |
| screw | 035.png | good | 0.46 | pass | - | - | 63% |
| screw | 000.png | manipulated_front | 0.57 | DEFECT | manipulated_front | Excessive clamping, crimping or forming force | 67% |
| screw | 016.png | manipulated_front | 0.59 | DEFECT | manipulated_front | Excessive clamping, crimping or forming force | 80% |
| screw | 012.png | manipulated_front | 0.44 | pass | - | - | 68% |
| screw | 006.png | scratch_head | 0.52 | DEFECT | scratch_head | Contact with worn guide rail, fixture or conveyor edge | 76% |
| screw | 010.png | scratch_head | 0.56 | DEFECT | scratch_head | Contact with worn guide rail, fixture or conveyor edge | 76% |
| screw | 003.png | scratch_head | 0.50 | DEFECT | scratch_head | Contact with worn guide rail, fixture or conveyor edge | 65% |
| screw | 016.png | scratch_neck | 0.71 | DEFECT | scratch_neck | Contact with worn guide rail, fixture or conveyor edge | 86% |
| screw | 002.png | scratch_neck | 0.50 | DEFECT | scratch_neck | Contact with worn guide rail, fixture or conveyor edge | 62% |
| screw | 009.png | scratch_neck | 0.73 | DEFECT | scratch_neck | Contact with worn guide rail, fixture or conveyor edge | 88% |
| screw | 010.png | thread_side | 0.43 | pass | - | - | 69% |
| screw | 013.png | thread_side | 0.45 | pass | - | - | 63% |
| screw | 008.png | thread_side | 0.50 | pass | - | - | 51% |
| screw | 000.png | thread_top | 0.64 | DEFECT | thread_top | Worn thread-rolling dies | 81% |
| screw | 005.png | thread_top | 0.61 | DEFECT | thread_top | Worn thread-rolling dies | 79% |
| screw | 020.png | thread_top | 0.63 | DEFECT | thread_top | Worn thread-rolling dies | 84% |
| tile | 024.png | good | 0.34 | pass | - | - | 88% |
| tile | 029.png | good | 0.21 | pass | - | - | 97% |
| tile | 023.png | good | 0.28 | pass | - | - | 93% |
| tile | 016.png | crack | 0.81 | DEFECT | crack | Thermal shock or uneven cooling | 91% |
| tile | 012.png | crack | 0.79 | DEFECT | crack | Thermal shock or uneven cooling | 92% |
| tile | 013.png | crack | 0.74 | DEFECT | crack | Thermal shock or uneven cooling | 90% |
| tile | 001.png | glue_strip | 0.76 | DEFECT | glue_strip | Glue dispenser over-dosing or dripping | 90% |
| tile | 000.png | glue_strip | 0.76 | DEFECT | glue_strip | Glue dispenser over-dosing or dripping | 93% |
| tile | 008.png | glue_strip | 0.77 | DEFECT | glue_strip | Glue dispenser over-dosing or dripping | 89% |
| tile | 015.png | gray_stroke | 0.67 | DEFECT | gray_stroke | Local overheating / burn in drying or curing | 85% |
| tile | 000.png | gray_stroke | 0.56 | DEFECT | gray_stroke | Local overheating / burn in drying or curing | 77% |
| tile | 012.png | gray_stroke | 0.47 | pass | - | - | 60% |
| tile | 009.png | oil | 0.67 | DEFECT | oil | Lubricant or hydraulic leak above the product path | 90% |
| tile | 017.png | oil | 0.63 | DEFECT | oil | Lubricant or hydraulic leak above the product path | 86% |
| tile | 001.png | oil | 0.67 | DEFECT | oil | Lubricant or hydraulic leak above the product path | 89% |
| tile | 002.png | rough | 0.59 | DEFECT | gray_stroke | Local overheating / burn in drying or curing | 65% |
| tile | 004.png | rough | 0.54 | DEFECT | rough | Worn polishing / forming surface | 65% |
| tile | 009.png | rough | 0.58 | DEFECT | rough | Worn polishing / forming surface | 69% |
| toothbrush | 001.png | good | 0.41 | pass | - | - | 76% |
| toothbrush | 009.png | good | 0.46 | pass | - | - | 62% |
| toothbrush | 002.png | good | 0.42 | pass | - | - | 72% |
| toothbrush | 000.png | defective | 0.78 | DEFECT | defective | Forming / moulding process variation | 92% |
| toothbrush | 019.png | defective | 0.80 | DEFECT | defective | Forming / moulding process variation | 93% |
| toothbrush | 012.png | defective | 0.82 | DEFECT | defective | Forming / moulding process variation | 90% |
| transistor | 055.png | good | 0.39 | pass | - | - | 80% |
| transistor | 037.png | good | 0.38 | pass | - | - | 80% |
| transistor | 004.png | good | 0.30 | pass | - | - | 92% |
| transistor | 005.png | bent_lead | 0.58 | DEFECT | bent_lead | Excessive clamping, crimping or forming force | 63% |
| transistor | 009.png | bent_lead | 0.54 | DEFECT | bent_lead | Feeder / transfer jam or mis-feed | 71% |
| transistor | 000.png | bent_lead | 0.59 | DEFECT | bent_lead | Feeder / transfer jam or mis-feed | 65% |
| transistor | 004.png | cut_lead | 0.55 | DEFECT | cut_lead | Cutting blade misaligned or mis-timed | 74% |
| transistor | 008.png | cut_lead | 0.53 | DEFECT | cut_lead | Cutting blade misaligned or mis-timed | 72% |
| transistor | 007.png | cut_lead | 0.52 | DEFECT | cut_lead | Cutting blade misaligned or mis-timed | 59% |
| transistor | 002.png | damaged_case | 0.51 | DEFECT | damaged_case | Mechanical impact during handling or conveying | 70% |
| transistor | 001.png | damaged_case | 0.55 | DEFECT | damaged_case | Mechanical impact during handling or conveying | 81% |
| transistor | 006.png | damaged_case | 0.54 | DEFECT | damaged_case | Mechanical impact during handling or conveying | 78% |
| transistor | 003.png | misplaced | 0.37 | pass | - | - | 83% |
| transistor | 001.png | misplaced | 0.56 | DEFECT | misplaced | Wrong component or orientation from the feeder | 50% |
| transistor | 009.png | misplaced | 0.53 | DEFECT | misplaced | Wrong component or orientation from the feeder | 53% |
| visa_candle | 0286.jpg | good | 0.35 | pass | - | - | 86% |
| visa_candle | 0394.jpg | good | 0.37 | pass | - | - | 82% |
| visa_candle | 0688.jpg | good | 0.42 | pass | - | - | 73% |
| visa_candle | 000.jpg | chunk_of_wax_missing | 0.48 | pass | - | - | 57% |
| visa_candle | 003.jpg | chunk_of_wax_missing | 0.61 | DEFECT | weird_candle_wick | Airborne particles or fibres in the production area | 44% |
| visa_candle | 008.jpg | chunk_of_wax_missing | 0.64 | DEFECT | chunk_of_wax_missing | Mechanical impact during handling or conveying | 71% |
| visa_candle | 053.jpg | combined | 0.55 | DEFECT | combined | Process out of control (several parameters drifting) | 46% |
| visa_candle | 006.jpg | combined | 0.61 | DEFECT | damaged_corner_of_packaging | Mechanical impact during handling or conveying | 66% |
| visa_candle | 034.jpg | combined | 0.56 | DEFECT | damaged_corner_of_packaging | Mechanical impact during handling or conveying | 68% |
| visa_candle | 011.jpg | damaged_corner_of_packaging | 0.50 | DEFECT | damaged_corner_of_packaging | Mechanical impact during handling or conveying | 65% |
| visa_candle | 021.jpg | damaged_corner_of_packaging | 0.60 | DEFECT | damaged_corner_of_packaging | Mechanical impact during handling or conveying | 71% |
| visa_candle | 026.jpg | damaged_corner_of_packaging | 0.64 | DEFECT | damaged_corner_of_packaging | Mechanical impact during handling or conveying | 76% |
| visa_candle | 054.jpg | different_colour_spot | 0.48 | pass | - | - | 56% |
| visa_candle | 049.jpg | different_colour_spot | 0.57 | DEFECT | different_colour_spot | Local overheating / burn in drying or curing | 60% |
| visa_candle | 041.jpg | different_colour_spot | 0.55 | DEFECT | different_colour_spot | Local overheating / burn in drying or curing | 44% |
| visa_candle | 067.jpg | extra_wax_in_candle | 0.68 | DEFECT | wax_melded_out_of_the_candle | Excessive clamping, crimping or forming force | 68% |
| visa_candle | 064.jpg | extra_wax_in_candle | 0.77 | DEFECT | extra_wax_in_candle | Wrong component or orientation from the feeder | 77% |
| visa_candle | 065.jpg | extra_wax_in_candle | 0.71 | DEFECT | damaged_corner_of_packaging | Mechanical impact during handling or conveying | 57% |
| visa_candle | 076.jpg | foreign_particals_on_candle | 0.65 | DEFECT | foreign_particals_on_candle | Airborne particles or fibres in the production area | 68% |
| visa_candle | 075.jpg | foreign_particals_on_candle | 0.64 | DEFECT | foreign_particals_on_candle | Airborne particles or fibres in the production area | 67% |
| visa_candle | 080.jpg | foreign_particals_on_candle | 0.63 | DEFECT | foreign_particals_on_candle | Airborne particles or fibres in the production area | 68% |
| visa_candle | 095.jpg | wax_melded_out_of_the_candle | 0.56 | DEFECT | wax_melded_out_of_the_candle | Excessive clamping, crimping or forming force | 64% |
| visa_candle | 094.jpg | wax_melded_out_of_the_candle | 0.61 | DEFECT | wax_melded_out_of_the_candle | Excessive clamping, crimping or forming force | 52% |
| visa_candle | 099.jpg | wax_melded_out_of_the_candle | 0.81 | DEFECT | wax_melded_out_of_the_candle | Excessive clamping, crimping or forming force | 77% |
| visa_candle | 031.jpg | weird_candle_wick | 0.56 | DEFECT | weird_candle_wick | Airborne particles or fibres in the production area | 58% |
| visa_candle | 033.jpg | weird_candle_wick | 0.53 | DEFECT | combined | Process out of control (several parameters drifting) | 49% |
| visa_candle | 032.jpg | weird_candle_wick | 0.54 | DEFECT | combined | Process out of control (several parameters drifting) | 68% |
| visa_capsules | 552.jpg | good | 0.47 | pass | - | - | 59% |
| visa_capsules | 394.jpg | good | 0.46 | pass | - | - | 63% |
| visa_capsules | 026.jpg | good | 0.52 | DEFECT | combined | Process out of control (several parameters drifting) | 66% |
| visa_capsules | 000.jpg | bubble | 0.43 | pass | - | - | 71% |
| visa_capsules | 019.jpg | bubble | 0.52 | DEFECT | combined | Process out of control (several parameters drifting) | 69% |
| visa_capsules | 012.jpg | bubble | 0.41 | pass | - | - | 75% |
| visa_capsules | 087.jpg | combined | 0.51 | DEFECT | combined | Process out of control (several parameters drifting) | 66% |
| visa_capsules | 091.jpg | combined | 0.42 | pass | - | - | 71% |
| visa_capsules | 072.jpg | combined | 0.66 | DEFECT | combined | Process out of control (several parameters drifting) | 80% |
| visa_cashew | 260.jpg | good | 0.46 | pass | - | - | 62% |
| visa_cashew | 460.jpg | good | 0.42 | pass | - | - | 72% |
| visa_cashew | 012.jpg | good | 0.35 | pass | - | - | 86% |
| visa_cashew | 007.jpg | burnt | 0.62 | DEFECT | burnt | Local overheating / burn in drying or curing | 53% |
| visa_cashew | 052.jpg | burnt | 0.53 | DEFECT | combined | Process out of control (several parameters drifting) | 48% |
| visa_cashew | 001.jpg | burnt | 0.49 | pass | - | - | 53% |
| visa_cashew | 042.jpg | combined | 0.78 | DEFECT | small_holes | Sharp protrusion on fixture, conveyor or tool | 72% |
| visa_cashew | 060.jpg | combined | 0.58 | DEFECT | combined | Process out of control (several parameters drifting) | 60% |
| visa_cashew | 058.jpg | combined | 0.52 | DEFECT | same_colour_spot | Local overheating / burn in drying or curing | 62% |
| visa_cashew | 012.jpg | corner_or_edge_breakage | 0.78 | DEFECT | corner_or_edge_breakage | Mechanical impact during handling or conveying | 81% |
| visa_cashew | 020.jpg | corner_or_edge_breakage | 0.77 | DEFECT | corner_or_edge_breakage | Mechanical impact during handling or conveying | 81% |
| visa_cashew | 024.jpg | corner_or_edge_breakage | 0.67 | DEFECT | corner_or_edge_breakage | Mechanical impact during handling or conveying | 75% |
| visa_cashew | 027.jpg | different_colour_spot | 0.76 | DEFECT | corner_or_edge_breakage | Mechanical impact during handling or conveying | 63% |
| visa_cashew | 028.jpg | different_colour_spot | 0.74 | DEFECT | burnt | Local overheating / burn in drying or curing | 63% |
| visa_cashew | 030.jpg | different_colour_spot | 0.84 | DEFECT | small_holes | Sharp protrusion on fixture, conveyor or tool | 58% |
| visa_cashew | 032.jpg | middle_breakage | 0.71 | DEFECT | middle_breakage | Mechanical impact during handling or conveying | 58% |
| visa_cashew | 036.jpg | middle_breakage | 0.60 | DEFECT | combined | Process out of control (several parameters drifting) | 71% |
| visa_cashew | 035.jpg | middle_breakage | 0.70 | DEFECT | middle_breakage | Mechanical impact during handling or conveying | 66% |
| visa_cashew | 054.jpg | same_colour_spot | 0.44 | pass | - | - | 69% |
| visa_cashew | 059.jpg | same_colour_spot | 0.50 | pass | - | - | 51% |
| visa_cashew | 044.jpg | same_colour_spot | 0.39 | pass | - | - | 78% |
| visa_cashew | 067.jpg | small_holes | 0.51 | DEFECT | same_colour_spot | Local overheating / burn in drying or curing | 39% |
| visa_cashew | 040.jpg | small_holes | 0.69 | DEFECT | small_holes | Sharp protrusion on fixture, conveyor or tool | 64% |
| visa_cashew | 066.jpg | small_holes | 0.53 | DEFECT | different_colour_spot | Local overheating / burn in drying or curing | 54% |
| visa_cashew | 088.jpg | small_scratches | 0.48 | pass | - | - | 55% |
| visa_cashew | 081.jpg | small_scratches | 0.44 | pass | - | - | 66% |
| visa_cashew | 086.jpg | small_scratches | 0.55 | DEFECT | small_scratches | Contact with worn guide rail, fixture or conveyor edge | 46% |
| visa_cashew | 094.jpg | stuck_together | 0.76 | DEFECT | corner_or_edge_breakage | Mechanical impact during handling or conveying | 65% |
| visa_cashew | 095.jpg | stuck_together | 0.76 | DEFECT | corner_or_edge_breakage | Mechanical impact during handling or conveying | 71% |
| visa_cashew | 097.jpg | stuck_together | 0.73 | DEFECT | stuck_together | Wrong component or orientation from the feeder | 71% |
| visa_chewinggum | 272.jpg | good | 0.33 | pass | - | - | 89% |
| visa_chewinggum | 461.jpg | good | 0.41 | pass | - | - | 74% |
| visa_chewinggum | 012.jpg | good | 0.40 | pass | - | - | 78% |
| visa_chewinggum | 058.jpg | chunk_of_gum_missing | 0.68 | DEFECT | combined | Process out of control (several parameters drifting) | 74% |
| visa_chewinggum | 054.jpg | chunk_of_gum_missing | 0.75 | DEFECT | chunk_of_gum_missing | Mechanical impact during handling or conveying | 62% |
| visa_chewinggum | 043.jpg | chunk_of_gum_missing | 0.70 | DEFECT | combined | Process out of control (several parameters drifting) | 82% |
| visa_chewinggum | 001.jpg | combined | 0.67 | DEFECT | chunk_of_gum_missing | Mechanical impact during handling or conveying | 59% |
| visa_chewinggum | 044.jpg | combined | 0.64 | DEFECT | combined | Process out of control (several parameters drifting) | 76% |
| visa_chewinggum | 021.jpg | combined | 0.82 | DEFECT | combined | Process out of control (several parameters drifting) | 84% |
| visa_chewinggum | 027.jpg | corner_missing | 0.71 | DEFECT | corner_missing | Mechanical impact during handling or conveying | 66% |
| visa_chewinggum | 005.jpg | corner_missing | 0.74 | DEFECT | combined | Process out of control (several parameters drifting) | 79% |
| visa_chewinggum | 031.jpg | corner_missing | 0.37 | pass | - | - | 82% |
| visa_chewinggum | 071.jpg | scratches | 0.60 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 69% |
| visa_chewinggum | 073.jpg | scratches | 0.49 | pass | - | - | 52% |
| visa_chewinggum | 069.jpg | scratches | 0.62 | DEFECT | scratches | Contact with worn guide rail, fixture or conveyor edge | 70% |
| visa_chewinggum | 078.jpg | similar_colour_spot | 0.60 | DEFECT | similar_colour_spot | Local overheating / burn in drying or curing | 70% |
| visa_chewinggum | 099.jpg | similar_colour_spot | 0.68 | DEFECT | similar_colour_spot | Local overheating / burn in drying or curing | 70% |
| visa_chewinggum | 094.jpg | similar_colour_spot | 0.60 | DEFECT | combined | Process out of control (several parameters drifting) | 75% |
| visa_fryum | 260.jpg | good | 0.41 | pass | - | - | 74% |
| visa_fryum | 460.jpg | good | 0.41 | pass | - | - | 75% |
| visa_fryum | 012.jpg | good | 0.43 | pass | - | - | 70% |
| visa_fryum | 003.jpg | burnt | 0.67 | DEFECT | burnt | Local overheating / burn in drying or curing | 54% |
| visa_fryum | 009.jpg | burnt | 0.65 | DEFECT | similar_colour_spot | Local overheating / burn in drying or curing | 53% |
| visa_fryum | 008.jpg | burnt | 0.80 | DEFECT | burnt | Local overheating / burn in drying or curing | 77% |
| visa_fryum | 082.jpg | combined | 0.64 | DEFECT | similar_colour_spot | Local overheating / burn in drying or curing | 64% |
| visa_fryum | 081.jpg | combined | 0.66 | DEFECT | fryum_stuck_together | Wrong component or orientation from the feeder | 71% |
| visa_fryum | 017.jpg | combined | 0.60 | DEFECT | corner_or_edge_breakage | Mechanical impact during handling or conveying | 52% |
| visa_fryum | 010.jpg | corner_or_edge_breakage | 0.71 | DEFECT | small_scratches | Contact with worn guide rail, fixture or conveyor edge | 64% |
| visa_fryum | 011.jpg | corner_or_edge_breakage | 0.70 | DEFECT | corner_or_edge_breakage | Mechanical impact during handling or conveying | 72% |
| visa_fryum | 012.jpg | corner_or_edge_breakage | 0.72 | DEFECT | corner_or_edge_breakage | Mechanical impact during handling or conveying | 78% |
| visa_fryum | 036.jpg | different_colour_spot | 0.50 | DEFECT | different_colour_spot | Local overheating / burn in drying or curing | 61% |
| visa_fryum | 021.jpg | different_colour_spot | 0.58 | DEFECT | small_scratches | Contact with worn guide rail, fixture or conveyor edge | 69% |
| visa_fryum | 033.jpg | different_colour_spot | 0.58 | DEFECT | different_colour_spot | Local overheating / burn in drying or curing | 69% |
| visa_fryum | 041.jpg | fryum_stuck_together | 0.72 | DEFECT | burnt | Local overheating / burn in drying or curing | 55% |
| visa_fryum | 051.jpg | fryum_stuck_together | 0.74 | DEFECT | fryum_stuck_together | Wrong component or orientation from the feeder | 73% |
| visa_fryum | 049.jpg | fryum_stuck_together | 0.68 | DEFECT | fryum_stuck_together | Wrong component or orientation from the feeder | 76% |
| visa_fryum | 077.jpg | middle_breakage | 0.63 | DEFECT | middle_breakage | Mechanical impact during handling or conveying | 53% |
| visa_fryum | 072.jpg | middle_breakage | 0.68 | DEFECT | middle_breakage | Mechanical impact during handling or conveying | 75% |
| visa_fryum | 061.jpg | middle_breakage | 0.58 | DEFECT | middle_breakage | Mechanical impact during handling or conveying | 50% |
| visa_fryum | 088.jpg | similar_colour_spot | 0.57 | DEFECT | similar_colour_spot | Local overheating / burn in drying or curing | 63% |
| visa_fryum | 086.jpg | similar_colour_spot | 0.62 | DEFECT | similar_colour_spot | Local overheating / burn in drying or curing | 59% |
| visa_fryum | 099.jpg | similar_colour_spot | 0.56 | DEFECT | different_colour_spot | Local overheating / burn in drying or curing | 50% |
| visa_fryum | 092.jpg | small_scratches | 0.50 | DEFECT | small_scratches | Contact with worn guide rail, fixture or conveyor edge | 44% |