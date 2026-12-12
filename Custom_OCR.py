"""
Custom-Object OCR: YOLOv3 (detect Test Name / Value / Unit / Reference Value) + Tesseract (read text) -> CSV

Usage:
    python Custom_OCR.py --image report.jpg
    python Custom_OCR.py --image report.jpg --out results/report.csv --save-vis

Needs in ./model :  yolov3-custom.cfg, yolov3-custom_final.weights, obj.names
"""
import argparse, os, csv
import cv2
import numpy as np
import pytesseract

# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"   # Windows only

MODEL_DIR = "model"
CFG, WEIGHTS, NAMES = (os.path.join(MODEL_DIR, f) for f in
                       ("yolov3-custom.cfg", "yolov3-custom_final.weights", "obj.names"))
CLASSES = ["test_name", "value", "unit", "reference_value"]


# ---------------------------------------------------------------- YOLO
def load_net():
    for p in (CFG, WEIGHTS):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found. Put the trained files in the 'model' folder.")
    net = cv2.dnn.readNetFromDarknet(CFG, WEIGHTS)
    names = [l.strip() for l in open(NAMES)] if os.path.exists(NAMES) else CLASSES
    return net, names


def detect(net, img, conf_thr=0.4, nms_thr=0.4, size=416):
    H, W = img.shape[:2]
    blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (size, size), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(net.getUnconnectedOutLayersNames())
    boxes, confs, ids = [], [], []
    for out in outs:
        for d in out:
            scores = d[5:]
            cid = int(np.argmax(scores))
            conf = float(scores[cid] * d[4])
            if conf < conf_thr:
                continue
            cx, cy, w, h = d[0] * W, d[1] * H, d[2] * W, d[3] * H
            boxes.append([int(cx - w / 2), int(cy - h / 2), int(w), int(h)])
            confs.append(conf); ids.append(cid)
    keep = cv2.dnn.NMSBoxes(boxes, confs, conf_thr, nms_thr)
    keep = np.array(keep).flatten() if len(keep) else []
    res = []
    for i in keep:
        x, y, w, h = boxes[i]
        x, y = max(x, 0), max(y, 0)
        res.append((ids[i], confs[i], (x, y, min(x + w, W), min(y + h, H))))
    return res


# ---------------------------------------------------------------- Preprocess + Tesseract
def preprocess(crop):
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)   # blow up 3x
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)                              # grayscale
    gray = cv2.GaussianBlur(gray, (3, 3), 0)                                   # small blur
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  # white text / black bg (Otsu)
    return cv2.bitwise_not(th)                                                 # black text / white bg for Tesseract


def ocr(crop):
    txt = pytesseract.image_to_string(preprocess(crop), config="--psm 6")
    return [l.strip() for l in txt.splitlines() if l.strip()]


# ---------------------------------------------------------------- Post-processing
UNIT_FIX = {"ng/di": "ng/dl", "ng/d1": "ng/dl", "va/dl": "ug/dl", "pg/dl": "ug/dl", "po/di": "ug/dl",
            "ug/di": "ug/dl", "plu/mi": "uIU/ml", "ulu/ml": "uIU/ml", "ulu/mi": "uIU/ml", "uiu/ml": "uIU/ml"}


def clean_unit(t):
    t = t.strip().replace("\u00b5", "u").replace("\u03bc", "u")
    return UNIT_FIX.get(t.lower(), t)


def clean_ref(t):
    return t.strip().lstrip("}_|").replace(" ", "")


# ---------------------------------------------------------------- Row building
def to_rows(columns):
    """columns: {class: [(y_center, text), ...]} -> rows aligned by y position"""
    ref = max(columns.values(), key=len) if columns else []
    rows = []
    for yc, name in ref:
        row = {}
        for cls, items in columns.items():
            if items:
                row[cls] = min(items, key=lambda t: abs(t[0] - yc))[1]
        rows.append(row)
    return rows


def run(image_path, out_csv, save_vis):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read {image_path}")
    net, names = load_net()
    dets = detect(net, img)
    print(f"[YOLO] {len(dets)} regions detected")

    crops = []                                   # list of cropped objects (as in the task description)
    for cid, conf, (x1, y1, x2, y2) in dets:
        crops.append((names[cid], (x1, y1, x2, y2), img[y1:y2, x1:x2]))
        if save_vis:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{names[cid]} {conf:.2f}", (x1, max(y1 - 5, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # OCR every crop; each text line is placed at its approximate y position
    columns = {c: [] for c in CLASSES}
    for cls, (x1, y1, x2, y2), crop in crops:
        lines = ocr(crop)
        if not lines:
            continue
        step = (y2 - y1) / len(lines)
        for i, t in enumerate(lines):
            columns[cls].append((y1 + step * (i + 0.5), t))

    rows = to_rows(columns)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Test Name", "Unit", "Reference Value", "Value"])
        for r in rows:
            w.writerow([r.get("test_name", ""), clean_unit(r.get("unit", "")),
                        clean_ref(r.get("reference_value", "")), r.get("value", "")])
    print(f"[OK] CSV saved -> {out_csv}")
    if save_vis:
        vis = out_csv.rsplit(".", 1)[0] + "_boxes.jpg"
        cv2.imwrite(vis, img); print(f"[OK] Visualisation -> {vis}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-vis", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join("results", os.path.splitext(os.path.basename(a.image))[0] + ".csv")
    run(a.image, out, a.save_vis)
