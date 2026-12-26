# Robustness test: realistic photo conditions + unrelated images

Held-out test images, 2 normal + 2 defective per product, 36 products, each under 7 conditions. Product is auto-detected.

| Condition | Images | Product recognised | Verdict correct (defect / normal) | Both correct |
|---|---|---|---|---|
| original | 144 | 144/144 (100%) | 129/144 (90%) | 90% |
| jpeg q55 | 144 | 144/144 (100%) | 119/144 (83%) | 83% |
| brighter +20% | 144 | 144/144 (100%) | 122/144 (85%) | 85% |
| darker -20% | 144 | 144/144 (100%) | 128/144 (89%) | 89% |
| slight blur | 144 | 144/144 (100%) | 126/144 (88%) | 88% |
| half resolution | 144 | 144/144 (100%) | 128/144 (89%) | 89% |
| phone crop + jpeg | 144 | 144/144 (100%) | 114/144 (79%) | 79% |
| **all** | 1008 | 100% | 86% | 86% |

Mean time per image (all six agents, cuda): 219 ms.

## Unrelated images (should be recognised as NOT a trained product and sent to zero-shot mode, similarity < 0.945)

| Image | Closest product | Similarity | Sent to zero-shot |
|---|---|---|---|
| random noise | visa_pipe_fryum | 0.901 | yes |
| grey gradient | screw | 0.797 | yes |
| blank white | visa_pipe_fryum | 0.855 | yes |
| img0_1920x1200.jpg | mpdd_metal_plate | 0.913 | yes |
| img19_1920x1200.jpg | metal_nut | 0.910 | yes |
| img100.jpg | mpdd_metal_plate | 0.887 | yes |
| img101.jpg | mpdd_metal_plate | 0.909 | yes |
| img102.jpg | capsule | 0.932 | yes |
| img103.jpg | bottle | 0.920 | yes |
| img104.jpg | mpdd_metal_plate | 0.910 | yes |
| img105.jpg | mpdd_metal_plate | 0.791 | yes |
| TouchKeyboardThemeDark000.jpg | visa_macaroni2 | 0.928 | yes |
| TouchKeyboardThemeDark001.jpg | metal_nut | 0.905 | yes |
| TouchKeyboardThemeDark002.jpg | hazelnut | 0.913 | yes |
| TouchKeyboardThemeDark003.jpg | mpdd_metal_plate | 0.891 | yes |

15/15 unrelated images correctly treated as not a trained product.

## Failures

| Product | Image | Truth | Condition | Recognised as | Score | Verdict |
|---|---|---|---|---|---|---|
| btad_01 | 0010.jpg | good | phone crop + jpeg | btad_01 | 0.56 | DEFECT |
| btad_01 | 0003.jpg | good | phone crop + jpeg | btad_01 | 0.58 | DEFECT |
| btad_01 | 0046.jpg | defective | original | btad_01 | 0.33 | pass |
| btad_01 | 0046.jpg | defective | jpeg q55 | btad_01 | 0.36 | pass |
| btad_01 | 0046.jpg | defective | brighter +20% | btad_01 | 0.43 | pass |
| btad_01 | 0046.jpg | defective | darker -20% | btad_01 | 0.40 | pass |
| btad_01 | 0046.jpg | defective | slight blur | btad_01 | 0.37 | pass |
| btad_01 | 0046.jpg | defective | half resolution | btad_01 | 0.33 | pass |
| btad_02 | 0017.jpg | good | jpeg q55 | btad_02 | 0.52 | DEFECT |
| btad_02 | 0017.jpg | good | phone crop + jpeg | btad_02 | 0.59 | DEFECT |
| btad_02 | 0012.jpg | good | original | btad_02 | 0.51 | DEFECT |
| btad_02 | 0012.jpg | good | brighter +20% | btad_02 | 0.54 | DEFECT |
| btad_02 | 0012.jpg | good | darker -20% | btad_02 | 0.53 | DEFECT |
| btad_02 | 0012.jpg | good | slight blur | btad_02 | 0.53 | DEFECT |
| btad_02 | 0012.jpg | good | half resolution | btad_02 | 0.51 | DEFECT |
| btad_02 | 0012.jpg | good | phone crop + jpeg | btad_02 | 0.57 | DEFECT |
| capsule | 010.png | good | original | capsule | 0.50 | DEFECT |
| capsule | 010.png | good | jpeg q55 | capsule | 0.58 | DEFECT |
| capsule | 010.png | good | brighter +20% | capsule | 0.67 | DEFECT |
| capsule | 010.png | good | slight blur | capsule | 0.50 | DEFECT |
| capsule | 010.png | good | half resolution | capsule | 0.50 | DEFECT |
| capsule | 010.png | good | phone crop + jpeg | capsule | 0.55 | DEFECT |
| capsule | 003.png | good | jpeg q55 | capsule | 0.50 | DEFECT |
| capsule | 003.png | good | brighter +20% | capsule | 0.72 | DEFECT |
| capsule | 003.png | good | phone crop + jpeg | capsule | 0.52 | DEFECT |
| grid | 008.png | glue | original | grid | 0.41 | pass |
| grid | 008.png | glue | jpeg q55 | grid | 0.40 | pass |
| grid | 008.png | glue | brighter +20% | grid | 0.40 | pass |
| grid | 008.png | glue | darker -20% | grid | 0.40 | pass |
| grid | 008.png | glue | slight blur | grid | 0.41 | pass |
| grid | 008.png | glue | half resolution | grid | 0.41 | pass |
| grid | 008.png | glue | phone crop + jpeg | grid | 0.44 | pass |
| metal_nut | 003.png | good | jpeg q55 | metal_nut | 0.52 | DEFECT |
| mpdd_bracket_brown | 003.jpg | good | jpeg q55 | mpdd_bracket_brown | 0.51 | DEFECT |
| mpdd_bracket_brown | 003.jpg | good | brighter +20% | mpdd_bracket_brown | 0.51 | DEFECT |
| mpdd_bracket_brown | 003.jpg | good | darker -20% | mpdd_bracket_brown | 0.50 | DEFECT |
| mpdd_bracket_brown | 003.jpg | good | slight blur | mpdd_bracket_brown | 0.51 | DEFECT |
| mpdd_bracket_brown | 003.jpg | good | half resolution | mpdd_bracket_brown | 0.51 | DEFECT |
| mpdd_bracket_brown | 003.jpg | good | phone crop + jpeg | mpdd_bracket_brown | 0.60 | DEFECT |
| mpdd_bracket_white | 017.jpg | good | phone crop + jpeg | mpdd_bracket_white | 0.54 | DEFECT |
| mpdd_metal_plate | 003.jpg | good | jpeg q55 | mpdd_metal_plate | 0.52 | DEFECT |
| mpdd_tubes | 025.jpg | good | phone crop + jpeg | mpdd_tubes | 0.50 | DEFECT |
| pill | 010.png | good | jpeg q55 | pill | 0.60 | DEFECT |
| pill | 010.png | good | darker -20% | pill | 0.50 | DEFECT |
| pill | 010.png | good | phone crop + jpeg | pill | 0.52 | DEFECT |
| pill | 003.png | good | jpeg q55 | pill | 0.53 | DEFECT |
| pill | 003.png | good | phone crop + jpeg | pill | 0.51 | DEFECT |
| toothbrush | 001.png | good | jpeg q55 | toothbrush | 0.53 | DEFECT |
| toothbrush | 001.png | good | phone crop + jpeg | toothbrush | 0.54 | DEFECT |
| toothbrush | 009.png | good | jpeg q55 | toothbrush | 0.54 | DEFECT |
| toothbrush | 009.png | good | phone crop + jpeg | toothbrush | 0.55 | DEFECT |
| transistor | 002.png | damaged_case | darker -20% | transistor | 0.50 | pass |
| visa_candle | 0394.jpg | good | jpeg q55 | visa_candle | 0.50 | DEFECT |
| visa_candle | 0394.jpg | good | brighter +20% | visa_candle | 0.51 | DEFECT |
| visa_candle | 000.jpg | chunk_of_wax_missing | original | visa_candle | 0.48 | pass |
| visa_candle | 000.jpg | chunk_of_wax_missing | brighter +20% | visa_candle | 0.50 | pass |
| visa_candle | 000.jpg | chunk_of_wax_missing | slight blur | visa_candle | 0.49 | pass |
| visa_candle | 000.jpg | chunk_of_wax_missing | half resolution | visa_candle | 0.49 | pass |
| visa_capsules | 552.jpg | good | original | visa_capsules | 0.51 | DEFECT |
| visa_capsules | 552.jpg | good | jpeg q55 | visa_capsules | 0.51 | DEFECT |
| visa_capsules | 552.jpg | good | brighter +20% | visa_capsules | 0.51 | DEFECT |
| visa_capsules | 552.jpg | good | darker -20% | visa_capsules | 0.51 | DEFECT |
| visa_capsules | 552.jpg | good | slight blur | visa_capsules | 0.51 | DEFECT |
| visa_capsules | 552.jpg | good | half resolution | visa_capsules | 0.51 | DEFECT |
| visa_capsules | 552.jpg | good | phone crop + jpeg | visa_capsules | 0.51 | DEFECT |
| visa_capsules | 394.jpg | good | original | visa_capsules | 0.50 | DEFECT |
| visa_capsules | 394.jpg | good | jpeg q55 | visa_capsules | 0.51 | DEFECT |
| visa_capsules | 394.jpg | good | brighter +20% | visa_capsules | 0.50 | DEFECT |
| visa_capsules | 394.jpg | good | slight blur | visa_capsules | 0.51 | DEFECT |
| visa_capsules | 394.jpg | good | half resolution | visa_capsules | 0.50 | DEFECT |
| visa_capsules | 394.jpg | good | phone crop + jpeg | visa_capsules | 0.50 | DEFECT |
| visa_capsules | 000.jpg | bubble | original | visa_capsules | 0.45 | pass |
| visa_capsules | 000.jpg | bubble | jpeg q55 | visa_capsules | 0.45 | pass |
| visa_capsules | 000.jpg | bubble | brighter +20% | visa_capsules | 0.46 | pass |
| visa_capsules | 000.jpg | bubble | darker -20% | visa_capsules | 0.45 | pass |
| visa_capsules | 000.jpg | bubble | slight blur | visa_capsules | 0.44 | pass |
| visa_capsules | 000.jpg | bubble | half resolution | visa_capsules | 0.46 | pass |
| visa_capsules | 000.jpg | bubble | phone crop + jpeg | visa_capsules | 0.45 | pass |
| visa_capsules | 047.jpg | combined | brighter +20% | visa_capsules | 0.47 | pass |
| visa_cashew | 054.jpg | same_colour_spot | original | visa_cashew | 0.44 | pass |
| visa_cashew | 054.jpg | same_colour_spot | darker -20% | visa_cashew | 0.44 | pass |
| visa_cashew | 054.jpg | same_colour_spot | slight blur | visa_cashew | 0.44 | pass |
| visa_cashew | 054.jpg | same_colour_spot | half resolution | visa_cashew | 0.46 | pass |
| visa_cashew | 054.jpg | same_colour_spot | phone crop + jpeg | visa_cashew | 0.47 | pass |
| visa_chewinggum | 272.jpg | good | brighter +20% | visa_chewinggum | 0.57 | DEFECT |
| visa_chewinggum | 461.jpg | good | brighter +20% | visa_chewinggum | 0.62 | DEFECT |
| visa_fryum | 260.jpg | good | jpeg q55 | visa_fryum | 0.54 | DEFECT |
| visa_fryum | 260.jpg | good | brighter +20% | visa_fryum | 0.56 | DEFECT |
| visa_fryum | 260.jpg | good | darker -20% | visa_fryum | 0.52 | DEFECT |
| visa_fryum | 260.jpg | good | slight blur | visa_fryum | 0.50 | DEFECT |
| visa_fryum | 260.jpg | good | phone crop + jpeg | visa_fryum | 0.52 | DEFECT |
| visa_fryum | 460.jpg | good | jpeg q55 | visa_fryum | 0.52 | DEFECT |
| visa_fryum | 460.jpg | good | brighter +20% | visa_fryum | 0.53 | DEFECT |
| visa_fryum | 460.jpg | good | darker -20% | visa_fryum | 0.51 | DEFECT |
| visa_macaroni1 | 0394.jpg | good | jpeg q55 | visa_macaroni1 | 0.59 | DEFECT |
| visa_macaroni1 | 0394.jpg | good | phone crop + jpeg | visa_macaroni1 | 0.52 | DEFECT |
| visa_macaroni1 | 021.jpg | chip_around_edge_and_corner | original | visa_macaroni1 | 0.48 | pass |
| visa_macaroni1 | 021.jpg | chip_around_edge_and_corner | slight blur | visa_macaroni1 | 0.49 | pass |
| visa_macaroni1 | 021.jpg | chip_around_edge_and_corner | half resolution | visa_macaroni1 | 0.49 | pass |
| visa_macaroni1 | 021.jpg | chip_around_edge_and_corner | phone crop + jpeg | visa_macaroni1 | 0.45 | pass |
| visa_macaroni2 | 0286.jpg | good | jpeg q55 | visa_macaroni2 | 0.51 | DEFECT |
| visa_macaroni2 | 0394.jpg | good | original | visa_macaroni2 | 0.53 | DEFECT |
| visa_macaroni2 | 0394.jpg | good | jpeg q55 | visa_macaroni2 | 0.57 | DEFECT |
| visa_macaroni2 | 0394.jpg | good | brighter +20% | visa_macaroni2 | 0.54 | DEFECT |
| visa_macaroni2 | 0394.jpg | good | darker -20% | visa_macaroni2 | 0.53 | DEFECT |
| visa_macaroni2 | 0394.jpg | good | slight blur | visa_macaroni2 | 0.52 | DEFECT |
| visa_macaroni2 | 0394.jpg | good | half resolution | visa_macaroni2 | 0.53 | DEFECT |
| visa_macaroni2 | 0394.jpg | good | phone crop + jpeg | visa_macaroni2 | 0.54 | DEFECT |
| visa_macaroni2 | 018.jpg | color_spot_similar_to_the_object | original | visa_macaroni2 | 0.46 | pass |
| visa_macaroni2 | 018.jpg | color_spot_similar_to_the_object | darker -20% | visa_macaroni2 | 0.46 | pass |
| visa_macaroni2 | 018.jpg | color_spot_similar_to_the_object | slight blur | visa_macaroni2 | 0.47 | pass |
| visa_macaroni2 | 018.jpg | color_spot_similar_to_the_object | half resolution | visa_macaroni2 | 0.47 | pass |
| visa_macaroni2 | 018.jpg | color_spot_similar_to_the_object | phone crop + jpeg | visa_macaroni2 | 0.48 | pass |
| visa_pcb1 | 0286.jpg | good | phone crop + jpeg | visa_pcb1 | 0.50 | DEFECT |
| visa_pcb1 | 022.jpg | melt | original | visa_pcb1 | 0.43 | pass |
| visa_pcb1 | 022.jpg | melt | jpeg q55 | visa_pcb1 | 0.46 | pass |
| visa_pcb1 | 022.jpg | melt | darker -20% | visa_pcb1 | 0.50 | pass |
| visa_pcb1 | 022.jpg | melt | slight blur | visa_pcb1 | 0.44 | pass |
| visa_pcb1 | 022.jpg | melt | half resolution | visa_pcb1 | 0.43 | pass |
| visa_pcb1 | 022.jpg | melt | phone crop + jpeg | visa_pcb1 | 0.48 | pass |
| visa_pcb2 | 0286.jpg | good | original | visa_pcb2 | 0.51 | DEFECT |
| visa_pcb2 | 0286.jpg | good | jpeg q55 | visa_pcb2 | 0.54 | DEFECT |
| visa_pcb2 | 0286.jpg | good | brighter +20% | visa_pcb2 | 0.52 | DEFECT |
| visa_pcb2 | 0286.jpg | good | darker -20% | visa_pcb2 | 0.51 | DEFECT |
| visa_pcb2 | 0286.jpg | good | slight blur | visa_pcb2 | 0.51 | DEFECT |
| visa_pcb2 | 0286.jpg | good | half resolution | visa_pcb2 | 0.51 | DEFECT |
| visa_pcb2 | 0286.jpg | good | phone crop + jpeg | visa_pcb2 | 0.54 | DEFECT |
| visa_pcb2 | 0394.jpg | good | original | visa_pcb2 | 0.56 | DEFECT |
| visa_pcb2 | 0394.jpg | good | jpeg q55 | visa_pcb2 | 0.61 | DEFECT |
| visa_pcb2 | 0394.jpg | good | brighter +20% | visa_pcb2 | 0.56 | DEFECT |
| visa_pcb2 | 0394.jpg | good | darker -20% | visa_pcb2 | 0.55 | DEFECT |
| visa_pcb2 | 0394.jpg | good | slight blur | visa_pcb2 | 0.57 | DEFECT |
| visa_pcb2 | 0394.jpg | good | half resolution | visa_pcb2 | 0.56 | DEFECT |
| visa_pcb2 | 0394.jpg | good | phone crop + jpeg | visa_pcb2 | 0.56 | DEFECT |
| visa_pcb2 | 063.jpg | melt | slight blur | visa_pcb2 | 0.50 | pass |
| visa_pcb3 | 0694.jpg | good | jpeg q55 | visa_pcb3 | 0.53 | DEFECT |
| visa_pcb3 | 0694.jpg | good | brighter +20% | visa_pcb3 | 0.51 | DEFECT |
| visa_pcb3 | 0286.jpg | good | brighter +20% | visa_pcb3 | 0.51 | DEFECT |
| visa_pcb3 | 063.jpg | melt | phone crop + jpeg | visa_pcb3 | 0.49 | pass |
| visa_pcb4 | 0694.jpg | good | brighter +20% | visa_pcb4 | 0.50 | DEFECT |
| visa_pcb4 | 0694.jpg | good | phone crop + jpeg | visa_pcb4 | 0.50 | DEFECT |
| visa_pipe_fryum | 460.jpg | good | phone crop + jpeg | visa_pipe_fryum | 0.52 | DEFECT |