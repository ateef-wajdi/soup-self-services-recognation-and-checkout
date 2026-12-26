# SAIA 2133 Section 3 - Soup Self-Service Recognition & Checkout

Classes: Tom_Yam, Sup_Ayam, Sup_Tulang, Bihun_Sup, Mee_Tarik

## Files and order
| File | Where | What it does | Rubric |
|---|---|---|---|
| 01_prepare_dataset.ipynb | Colab | choose zip, check, split, sealed test set + SHA-256 | dataset rules |
| 02_preprocessing.ipynb | Colab | Stage 1 + filter/CLAHE comparison | C1 |
| 03_segmentation.ipynb | Colab | Stage 2 masks, portion ratio, numbers | C1 |
| 04_detection.ipynb | Colab GPU | YOLOv8n vs MobileNet-SSD, mAP, precision, recall | C2 |
| 05_classification.ipynb | Colab GPU | MobileNetV2, confusion matrix, F1, errors | C3 |
| 06_jetson_pipeline.ipynb | Jetson | static test, latency, RAM, live camera | C2, C4 |
| soup_utils.py | both | shared functions | |

Every Colab notebook asks you to choose files; nothing is read from a fixed upload path.

## Preparing the dataset zip
1. Take at least **30 original photos per class** (question paper minimum). The course dataset
   guide recommends 150 or more per class, which will give much better results.
2. Include **15-25 photos of the Station 3 prop-kit items** that match your case study.
3. Ask the stall operator for permission. Crop or blur any faces.
4. File names: `S3_Real_TomYam_001.jpg`, `S3_Prop_TomYam_001.jpg`, `S3_Pub_TomYam_001.jpg`.
5. In Roboflow, draw one box around each bowl (**include the whole bowl**).
6. Preprocessing: Auto-Orient and Resize "Fit within 640x640". **No augmentation.**
7. Export as **YOLOv8** and download the zip.

## Design choices (for the report and viva)
- The detector and CNN use **raw** pixels, in training and on the Jetson, so both match.
  Stage 1 pre-processing is applied to the bowl crop before Stage 2 segmentation.
- The test set holds only your own photos and is never augmented.
- The portion ratio is the visible food/ingredient area divided by the bowl area.
  It is an estimate, not a weight.

## Still to do yourself
- Change the placeholder prices and portion thresholds in `soup_utils.py`.
- Tune segmentation settings after looking at your real photos.
- Write your conclusions from your own results, plus the report, slides and video.
