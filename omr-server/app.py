from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import json
from typing import List, Dict, Any

app = FastAPI(title="Sada Pata OMR Scanner API", version="1.0.0")

# Allow Cloudflare Pages / local browser requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Normalized warped canvas dimensions (A4 portrait ratio: 900x1270)
WARP_W = 900
WARP_H = 1270
OPTIONS = ["ক", "খ", "গ", "ঘ"]

# Normalized ROI coordinates matching the 4-corner framed OMR body
# Column 1: Q1..Q20, Column 2: Q21..Q40
COLUMNS_CFG = [
    {"start_q": 1, "end_q": 20, "x_start": 0.145, "x_end": 0.305, "y_start": 0.065, "y_end": 0.945},
    {"start_q": 21, "end_q": 40, "x_start": 0.325, "x_end": 0.485, "y_start": 0.065, "y_end": 0.945},
]


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def find_corner_markers(gray: np.ndarray) -> np.ndarray:
    """
    Detect the 4 dark square corner alignment markers on the OMR sheet.
    Falls back to extreme quad corners if marker filtering is too strict.
    """
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 12
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []

    min_area = (w * h) * 0.0004
    max_area = (w * h) * 0.03

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect = cw / float(ch) if ch > 0 else 0
        if 0.7 <= aspect <= 1.35:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if len(approx) >= 4:
                cx, cy = x + cw / 2.0, y + ch / 2.0
                candidates.append((cx, cy, area))

    if len(candidates) < 4:
        raise ValueError("৪ কোণার কালো বর্গ (Corner Markers) স্পষ্টভাবে শনাক্ত করা যায়নি।")

    # Pick candidate closest to each of the 4 image quadrants
    quadrants = [
        (0, 0),
        (w, 0),
        (w, h),
        (0, h),
    ]
    selected = []
    for qx, qy in quadrants:
        best = min(candidates, key=lambda c: (c[0] - qx) ** 2 + (c[1] - qy) ** 2)
        selected.append([best[0], best[1]])

    return order_points(np.array(selected, dtype="float32"))


def warp_omr_sheet(image: np.ndarray) -> np.ndarray:
    """Perspective-warp the OMR sheet into a clean 900x1270 portrait plane."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    src_pts = find_corner_markers(gray)

    margin_x = 24
    margin_y = 24
    dst_pts = np.array(
        [
            [margin_x, margin_y],
            [WARP_W - margin_x, margin_y],
            [WARP_W - margin_x, WARP_H - margin_y],
            [margin_x, WARP_H - margin_y],
        ],
        dtype="float32",
    )

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(image, matrix, (WARP_W, WARP_H))


def sample_bubbles(warped: np.ndarray) -> Dict[int, List[float]]:
    """
    Compute darkness fill ratio (0.0 to 1.0) for each option (ক, খ, গ, ঘ)
    across questions 1..40 in two columns (1-20, 21-40).
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    # Remove red ink bias so dark ballpoint marks stand out clearly
    _, _, r_channel = cv2.split(warped)
    enhanced = cv2.min(gray, r_channel)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm = clahe.apply(enhanced)

    # Adaptive binary mask where filled bubbles are 255
    mask = cv2.adaptiveThreshold(
        norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )

    ratios: Dict[int, List[float]] = {}
    radius = 9

    for col in COLUMNS_CFG:
        q_count = col["end_q"] - col["start_q"] + 1
        x0 = int(col["x_start"] * WARP_W)
        x1 = int(col["x_end"] * WARP_W)
        y0 = int(col["y_start"] * WARP_H)
        y1 = int(col["y_end"] * WARP_H)

        row_step = (y1 - y0) / float(q_count)
        opt_step = (x1 - x0) / 4.0

        for idx in range(q_count):
            q_num = col["start_q"] + idx
            cy = int(y0 + (idx + 0.5) * row_step)
            q_ratios = []

            for opt_idx in range(4):
                cx = int(x0 + (opt_idx + 0.5) * opt_step)
                patch = mask[max(0, cy - radius) : cy + radius + 1, max(0, cx - radius) : cx + radius + 1]
                if patch.size == 0:
                    q_ratios.append(0.0)
                else:
                    q_ratios.append(float(np.count_nonzero(patch)) / float(patch.size))

            ratios[q_num] = q_ratios

    return ratios


def grade_sheet(
    ratios: Dict[int, List[float]],
    answer_key: Dict[str, str],
    total_questions: int,
    negative_mark: float,
    fill_threshold: float = 0.42,
) -> Dict[str, Any]:
    """Grade 1..total_questions while keeping 1..40 scan data available."""
    correct = 0
    wrong = 0
    invalid = 0
    blank = 0
    details: List[Dict[str, Any]] = []

    for q in range(1, 41):
        q_ratios = ratios.get(q, [0.0, 0.0, 0.0, 0.0])
        marked = [OPTIONS[i] for i, val in enumerate(q_ratios) if val >= fill_threshold]

        if len(marked) == 0:
            status = "blank"
            detected = None
        elif len(marked) > 1:
            status = "invalid"
            detected = ",".join(marked)
        else:
            detected = marked[0]
            expected = answer_key.get(str(q))
            if expected and detected == expected:
                status = "correct"
            else:
                status = "wrong"

        if q <= total_questions:
            if status == "correct":
                correct += 1
            elif status == "wrong":
                wrong += 1
            elif status == "invalid":
                invalid += 1
            else:
                blank += 1

        details.append(
            {
                "question": q,
                "detected": detected,
                "expected": answer_key.get(str(q)),
                "status": status,
                "ratios": [round(v, 3) for v in q_ratios],
            }
        )

    score = max(0.0, correct - (wrong * negative_mark))

    return {
        "total_questions": total_questions,
        "correct": correct,
        "wrong": wrong,
        "invalid": invalid,
        "blank": blank,
        "score": round(score, 2),
        "details": details,
    }


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "sada-pata-omr-opencv"}


@app.post("/api/scan-omr")
async def scan_omr(
    file: UploadFile = File(...),
    answer_key_json: str = Form("{}"),
    total_questions: int = Form(40),
    negative_mark: float = Form(0.25),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="শুধুমাত্র ছবি (JPG/PNG) আপলোড করুন।")

    try:
        raw_bytes = await file.read()
        np_arr = np.frombuffer(raw_bytes, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("ছবি ডিকোড করা যায়নি।")

        answer_key = json.loads(answer_key_json) if answer_key_json else {}
        warped = warp_omr_sheet(image)
        ratios = sample_bubbles(warped)
        result = grade_sheet(
            ratios=ratios,
            answer_key=answer_key,
            total_questions=max(1, min(40, total_questions)),
            negative_mark=max(0.0, negative_mark),
        )
        return {"success": True, "result": result}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"স্ক্যানিং ত্রুটি: {str(exc)}")