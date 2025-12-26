# anpr_simple.py
"""
Simple ANPR demo: capture from laptop camera, detect rectangular regions likely to be
license plates, run OCR (EasyOCR) and show extracted text.

Save as anpr_simple.py and run:
    python anpr_simple.py

Dependencies:
    pip install opencv-python easyocr imutils numpy
(You may need to install torch for EasyOCR first: see https://pytorch.org)
"""

import cv2
import numpy as np
import imutils
import easyocr
import time
from collections import OrderedDict

# ---------- Configurable parameters ----------
CAMERA_INDEX = 0            # 0 = default laptop camera
MIN_CONTOUR_AREA = 1500     # skip small contours (tune to your camera)
PLATE_ASPECT_MIN = 2.0      # min width/height ratio of plate candidate
PLATE_ASPECT_MAX = 6.0      # max width/height ratio
OCR_LANGS = ["en"]          # languages for EasyOCR (en should cover most plates)
SHOW_DEBUG = True           # if True, show intermediate windows
SAVE_DETECTIONS = False     # if True, pressing 's' will save detected crops
# ----------------------------------------------

reader = easyocr.Reader(OCR_LANGS, gpu=False)  # set gpu=True if you have CUDA

def preprocess_for_contours(gray):
    """Preprocess grayscale image to improve contour detection."""
    # reduce noise while keeping edges
    blur = cv2.bilateralFilter(gray, 9, 75, 75)
    # adaptive threshold or Canny
    edges = cv2.Canny(blur, 100, 200)
    # dilate to join edge segments
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=1)
    return edges

def find_plate_candidates(frame):
    """Return list of bounding boxes (x,y,w,h) that might be plates."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = preprocess_for_contours(gray)
    cnts = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    # sort by contour area (largest first)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:50]
    candidates = []

    for c in cnts:
        area = cv2.contourArea(c)
        if area < MIN_CONTOUR_AREA:
            continue
        # approximate contour to polygon
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        # many plates are roughly rectangular -> approx has 4 points
        x, y, w, h = cv2.boundingRect(approx)
        if h == 0:
            continue
        aspect = float(w) / float(h)
        # filter by aspect ratio
        if PLATE_ASPECT_MIN <= aspect <= PLATE_ASPECT_MAX:
            candidates.append((x, y, w, h, area, approx))
    return candidates

def ocr_plate(crop):
    """Run OCR on the cropped plate image and return cleaned text + confidence."""
    # convert to RGB for easyocr
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    # Optionally resize to make OCR more reliable
    h, w = rgb.shape[:2]
    scale = 400.0 / max(w, h)
    if scale < 1:
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)))
    # EasyOCR returns list of (bbox, text, conf)
    results = reader.readtext(rgb)
    # Join high-confidence results
    texts = []
    confs = []
    for bbox, text, conf in results:
        # clean text: keep letters and digits only and some symbols
        cleaned = "".join([c for c in text if c.isalnum() or c in "- "]).strip()
        if cleaned:
            texts.append(cleaned)
            confs.append(conf)
    if not texts:
        return "", 0.0
    # choose the text with highest conf
    best_idx = int(np.argmax(confs))
    return texts[best_idx], float(confs[best_idx])

def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Could not open camera index", CAMERA_INDEX)
        return

    last_seen = OrderedDict()  # to show stable detections (simple memory)
    save_counter = 0

    print("Starting camera. Press 'q' to quit, 's' to save cropped plate (if enabled).")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame. Exiting.")
            break

        frame = imutils.resize(frame, width=800)  # speed/visibility tradeoff
        display = frame.copy()

        candidates = find_plate_candidates(frame)
        detections = []

        for (x, y, w, h, area, approx) in candidates:
            # expand bounding box slightly to include whole plate
            pad_x = int(w * 0.03)
            pad_y = int(h * 0.12)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(frame.shape[1], x + w + pad_x)
            y2 = min(frame.shape[0], y + h + pad_y)
            crop = frame[y1:y2, x1:x2]

            plate_text, conf = ocr_plate(crop)
            # simple heuristics: license plates often contain digits; require minimal confidence
            if plate_text and (any(ch.isdigit() for ch in plate_text) or conf > 0.4):
                detections.append(((x1, y1, x2, y2), plate_text, conf))
                # draw
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{plate_text} ({conf:.2f})"
                cv2.putText(display, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # keep last_seen short history of detections for display
        timestamp = time.time()
        for bbox, text, conf in detections:
            last_seen[text] = timestamp
        # remove old entries
        keys_to_del = [k for k, v in last_seen.items() if timestamp - v > 4.0]
        for k in keys_to_del:
            del last_seen[k]

        # draw recent detections text
        y0 = 30
        for i, (text, ts) in enumerate(reversed(last_seen.items())):
            cv2.putText(display, f"Seen: {text}", (10, y0 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("ANPR - Press q to quit", display)

        # optional debug windows
        if SHOW_DEBUG:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = preprocess_for_contours(gray)
            cv2.imshow("Edges (debug)", edges)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s") and SAVE_DETECTIONS:
            # save each detected crop for inspection
            for bbox, text, conf in detections:
                x1, y1, x2, y2 = bbox
                crop = frame[y1:y2, x1:x2]
                fname = f"plate_{save_counter}_{text.replace(' ', '_')[:30]}.png"
                cv2.imwrite(fname, crop)
                print("Saved", fname)
                save_counter += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
