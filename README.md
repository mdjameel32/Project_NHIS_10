# Custom-Object OCR (YOLOv3 + Tesseract) - Lab Report -> CSV

Detects the **Test Name, Value, Unit, Reference Value** columns of a Thyrocare lab report with a custom-trained
YOLOv3, crops each region, preprocesses it, reads it with Tesseract and writes an editable **CSV**.

```
report.jpg -> YOLOv3 -> 4 boxes -> crop list -> resize 3x / gray / blur / Otsu / bitwise_not -> Tesseract -> CSV
```

## Folder structure
```
Custom_OCR_Project/
  Custom_OCR_Colab.ipynb   # full workflow on Google Colab (train + validate + infer + evaluate)
  Custom_OCR.py            # command-line inference:  python Custom_OCR.py --image yourimage.jpg
  split_dataset.py         # local train/val split + obj.data (optional, notebook does the same)
  obj.names                # 4 classes
  model/                   # put yolov3-custom.cfg, yolov3-custom_final.weights, obj.names here
  datasets/                # Dataset_OCR images (+ YOLO .txt labels)
  results/                 # CSV outputs, boxes, evaluation
```

## How to run
1. **Annotate** the 100 images (Roboflow / LabelImg, YOLO format, classes: `test_name, value, unit, reference_value`).
   The dataset zip contains images only, so this step is required before training.
2. Open `Custom_OCR_Colab.ipynb` in Google Colab (T4 GPU), run top to bottom. Training takes ~1.5-3 h.
3. Download `yolov3-custom.cfg`, `yolov3-custom_final.weights` from Drive `Custom_OCR/models/` into `./model/`.
4. Locally (needs Tesseract installed on the system):
   ```
   pip install -r requirements.txt
   python Custom_OCR.py --image datasets/Dataset_OCR/thyrocare_0_1174.jpg --save-vis
   ```
   Output: `results/thyrocare_0_1174.csv` (+ `_boxes.jpg`).

## Preprocessing (per cropped region)
`cv2.resize x3` -> grayscale -> Gaussian blur (3x3) -> Otsu threshold (inverted: white text on black) -> `bitwise_not`
(black text on white, which Tesseract reads best).

## Cost
Google Colab free tier + 15 GB Drive = **$0** for this project size.
