# Prompted Segmentation for Drywall QA

## Methodology
- Text-conditioned segmentation model (image encoder + CLIP text conditioning fused into decoder).
- Prompt conditioning trained with BCEWithLogitsLoss; metrics computed with Dice and mIoU.

## Data Preparation
- Unified both Roboflow datasets into a single split CSV: `data/processed/splits.csv`.
- Masks are binarized to `{0,255}` and exported as single-channel PNGs for evaluation.

### Split counts
| Split | Class | Count |
|---|---|---:|
| `test` | `crack` | 1 |
| `test` | `taping_area` | 1 |
| `train` | `crack` | 4 |
| `train` | `taping_area` | 4 |
| `val` | `crack` | 1 |
| `val` | `taping_area` | 1 |


## Results
- Split: `test`
- Threshold: `0.5`
- Avg inference time/image (sec): `0.1785163000022294`
- Checkpoint size: `350914903` bytes

| Prompt/Class | Dice | mIoU |
|---|---:|---:|
| `crack` | 0.594211 | 0.422689 |
| `taping_area` | 0.943344 | 0.892763 |

- Overall Dice: `0.7687776982784271`
- Overall mIoU: `0.6577262878417969`

## Train Summary
- Seed: `42`
- Device: `cuda`
- Epochs: `25`
- Image size: `512`
- Batch size: `4`
- Best val Dice: `0.7699589729309082`
- Train time (sec): `510.5620536804199`

## Visual Examples (orig | GT | pred)
- `crack_example_1.png`: reports\assets\visuals_test\crack_example_1.png
- `taping_area_example_1.png`: reports\assets\visuals_test\taping_area_example_1.png
