"""Shared functions for the soup project (only OpenCV + NumPy, so it runs on the Jetson)."""
import cv2
import numpy as np

CLASSES = ["Tom_Yam", "Sup_Ayam", "Sup_Tulang", "Bihun_Sup", "Mee_Tarik"]

# Placeholder prices (RM). Change them to the real prices at your stall.
PRICES = {"Tom_Yam": 7.00, "Sup_Ayam": 6.00, "Sup_Tulang": 9.00,
          "Bihun_Sup": 5.50, "Mee_Tarik": 8.00}


# ---------- Labels ----------
def read_labels(txt_path, width, height):
    """Read a YOLO label file and return [(class_id, x1, y1, x2, y2), ...] in pixels."""
    boxes = []
    with open(txt_path) as f:
        for line in f:
            v = line.split()
            if len(v) < 5:
                continue
            cls, p = int(v[0]), np.array(v[1:], dtype=float)
            cx, cy, w, h = p[:4]
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            boxes.append((cls, int(x1 * width), int(y1 * height),
                          int(x2 * width), int(y2 * height)))
    return boxes


# ---------- Stage 1: Pre-processing ----------
def gray_world(img):
    """White balance: make the average of B, G and R equal."""
    means = img.reshape(-1, 3).mean(axis=0)
    gain = means.mean() / (means + 1e-6)
    return np.clip(img * gain, 0, 255).astype(np.uint8)


def gamma_correct(img, target=128):
    """Automatic gamma: dark photos get brighter, very bright photos get darker."""
    mean = np.clip(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean(), 10, 245)
    gamma = np.clip(np.log(target / 255) / np.log(mean / 255), 0.6, 1.6)
    table = (255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return cv2.LUT(img, table)


def clahe_lab(img, clip=2.0):
    """CLAHE on the L channel only, so the food colours do not change."""
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def remove_highlights(img, v_min=240, s_max=40):
    """Find shiny spots (very bright, little colour) and fill them by inpainting."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 2] >= v_min) & (hsv[:, :, 1] <= s_max)).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    # A large bright area is a white bowl, not glare, so leave it alone.
    if mask.mean() / 255 > 0.08:
        return img
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)


def preprocess(img):
    out = gray_world(img)
    out = gamma_correct(out)
    out = remove_highlights(out)
    out = clahe_lab(out)
    return cv2.bilateralFilter(out, 7, 50, 50)


# ---------- Stage 2: Segmentation ----------
def find_bowl(img):
    """Bowl mask using Hough Circle. If no circle is found, use an ellipse in the middle."""
    h, w = img.shape[:2]
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)
    s = min(h, w)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=s,
                               param1=100, param2=30,
                               minRadius=int(s * 0.40), maxRadius=int(s * 0.55))
    mask = np.zeros((h, w), np.uint8)
    if circles is not None:
        x, y, r = circles[0][0]
        cv2.circle(mask, (int(x), int(y)), int(r), 255, -1)
    else:
        cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.47), int(h * 0.47)), 0, 0, 360, 255, -1)
    return mask


def clean_mask(mask):
    """Morphological opening removes small dots, closing fills small holes."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)


def food_kmeans(img, bowl, k=3):
    """K-Means in LAB. The cluster that covers most of the bowl rim is the bowl itself."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    pixels = lab[bowl > 0].astype(np.float32)
    mask = np.zeros(bowl.shape, np.uint8)
    if len(pixels) < k:
        return mask
    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    label_map = np.full(bowl.shape, -1)
    label_map[bowl > 0] = labels.ravel()

    size = max(3, int(min(bowl.shape) * 0.08)) | 1
    rim = bowl - cv2.erode(bowl, np.ones((size, size), np.uint8))
    rim_labels = label_map[rim > 0]
    rim_cluster = np.bincount(rim_labels[rim_labels >= 0], minlength=k).argmax()

    mask[(label_map >= 0) & (label_map != rim_cluster)] = 255
    # HSV threshold: remove white bowl / glare pixels (low colour, very bright)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 200), (180, 35, 255))
    mask[white > 0] = 0
    return clean_mask(mask)


def food_grabcut(img, bowl):
    """GrabCut, used to compare with K-Means."""
    gc = np.full(bowl.shape, cv2.GC_BGD, np.uint8)
    gc[bowl > 0] = cv2.GC_PR_BGD
    size = max(3, int(min(bowl.shape) * 0.25)) | 1
    gc[cv2.erode(bowl, np.ones((size, size), np.uint8)) > 0] = cv2.GC_PR_FGD
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.setRNGSeed(42)
    cv2.grabCut(img, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
    fg = np.isin(gc, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8) * 255
    return clean_mask(fg)


def segment(crop, method="kmeans"):
    """Return (bowl mask, food mask, region statistics) for one bowl image."""
    scale = min(1.0, 320 / max(crop.shape[:2]))          # smaller = faster
    small = cv2.resize(crop, None, fx=scale, fy=scale)
    bowl = find_bowl(small)
    func = food_kmeans if method == "kmeans" else food_grabcut
    food = cv2.bitwise_and(func(small, bowl), bowl)
    contours, _ = cv2.findContours(food, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    stats = {"food_px": int(np.count_nonzero(food)),
             "bowl_px": int(np.count_nonzero(bowl)),
             "perimeter_px": float(sum(cv2.arcLength(c, True) for c in contours))}
    stats["portion_ratio"] = stats["food_px"] / max(stats["bowl_px"], 1)
    size = (crop.shape[1], crop.shape[0])
    bowl = cv2.resize(bowl, size, interpolation=cv2.INTER_NEAREST)
    food = cv2.resize(food, size, interpolation=cv2.INTER_NEAREST)
    return bowl, food, stats


def portion_grade(ratio):
    if ratio < 0.30:
        return "Small"
    return "Normal" if ratio < 0.60 else "Large"


# ---------- Stage 3: Detection (ONNX with cv2.dnn) ----------
def _nms(boxes, scores, ids, conf):
    """boxes are [x, y, w, h]. NMS is done separately for each class."""
    results = []
    for c in np.unique(ids):
        idx = np.where(ids == c)[0]
        keep = cv2.dnn.NMSBoxes(boxes[idx].tolist(), scores[idx].tolist(), conf, 0.45)
        for k in np.array(keep).reshape(-1):
            x, y, w, h = boxes[idx][k]
            results.append((int(c), float(scores[idx][k]), int(x), int(y), int(x + w), int(y + h)))
    return results


def yolo_detect(net, img, conf=0.4, size=320):
    """Return [(class_id, score, x1, y1, x2, y2), ...] from a YOLOv8 ONNX model."""
    h, w = img.shape[:2]
    r = size / max(h, w)
    new_w, new_h = round(w * r), round(h * r)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)          # letterbox
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(img, (new_w, new_h))
    net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, (size, size), swapRB=True))
    out = net.forward()[0].T                                  # rows: cx, cy, w, h, scores
    ids = out[:, 4:].argmax(1)
    scores = out[:, 4:].max(1)
    keep = scores > conf
    b, ids, scores = out[keep, :4], ids[keep], scores[keep]
    boxes = np.stack([(b[:, 0] - b[:, 2] / 2 - pad_x) / r, (b[:, 1] - b[:, 3] / 2 - pad_y) / r,
                      b[:, 2] / r, b[:, 3] / r], axis=1)
    return _nms(boxes, scores, ids, conf)


def ssd_detect(net, img, anchors, conf=0.4, size=320):
    """Same output as yolo_detect, for the MobileNet-SSD ONNX model."""
    h, w = img.shape[:2]
    blob = cv2.dnn.blobFromImage(img, 1 / 127.5, (size, size), (127.5, 127.5, 127.5), swapRB=True)
    net.setInput(blob)
    outs = net.forward(net.getUnconnectedOutLayersNames())
    reg = [o for o in outs if o.shape[-1] == 4][0].reshape(-1, 4)
    logits = [o for o in outs if o.shape[-1] != 4][0].reshape(len(reg), -1)

    e = np.exp(logits - logits.max(1, keepdims=True))         # softmax
    probs = e / e.sum(1, keepdims=True)
    ids = probs[:, 1:].argmax(1)                              # column 0 is background
    scores = probs[:, 1:].max(1)
    keep = np.where(scores > conf)[0]
    keep = keep[np.argsort(-scores[keep])][:200]

    a, t = anchors[keep], reg[keep]
    aw, ah = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    cx = t[:, 0] / 10 * aw + a[:, 0] + aw / 2
    cy = t[:, 1] / 10 * ah + a[:, 1] + ah / 2
    bw = np.exp(np.minimum(t[:, 2] / 5, 4.1)) * aw
    bh = np.exp(np.minimum(t[:, 3] / 5, 4.1)) * ah
    sx, sy = w / size, h / size
    x1, x2 = np.clip((cx - bw / 2) * sx, 0, w), np.clip((cx + bw / 2) * sx, 0, w)
    y1, y2 = np.clip((cy - bh / 2) * sy, 0, h), np.clip((cy + bh / 2) * sy, 0, h)
    boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)      # kept inside the image
    return _nms(boxes, scores[keep], ids[keep], conf)


# ---------- Stage 4: Classification ----------
def classify(net, crop):
    """MobileNetV2 ONNX (normalisation is already inside the model)."""
    net.setInput(cv2.dnn.blobFromImage(crop, 1 / 255.0, (224, 224), swapRB=True))
    out = net.forward()[0]
    e = np.exp(out - out.max())
    probs = e / e.sum()
    i = int(probs.argmax())
    return i, float(probs[i])
