"""Classical, auditable lane detector: Canny -> ROI -> HoughLinesP -> slope split -> smoothing."""
from dataclasses import dataclass, field
import numpy as np
import cv2


@dataclass
class LaneConfig:
    canny_low: int = 50
    canny_high: int = 150
    blur_ksize: int = 5
    # trapezoid ROI as fractions of (width, height): bottom-left, top-left, top-right, bottom-right
    roi: tuple = ((0.05, 0.95), (0.42, 0.62), (0.58, 0.62), (0.95, 0.95))
    hough_threshold: int = 25
    min_line_len: int = 20
    max_line_gap: int = 60
    min_abs_slope: float = 0.4        # reject near-horizontal segments
    smoothing: float = 0.8            # EMA weight of the previous frame
    y_top_frac: float = 0.64          # how far up to draw the lanes
    lane_width_m: float = 3.6         # Egyptian ring-road lane ~3.5-3.75 m
    departure_warn_m: float = 0.5


def preprocess(frame, cfg):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # CLAHE lifts faint markings at night without blowing up the day images
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(gray, (cfg.blur_ksize, cfg.blur_ksize), 0)
    return cv2.Canny(blur, cfg.canny_low, cfg.canny_high)


def roi_mask(edges, cfg):
    h, w = edges.shape
    poly = np.array([[(int(x * w), int(y * h)) for x, y in cfg.roi]], np.int32)
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, poly, 255)
    return cv2.bitwise_and(edges, mask), poly


def split_by_slope(segments, width, cfg):
    """Left lane: negative slope, left half. Right lane: positive slope, right half."""
    left, right = [], []
    if segments is None:
        return left, right
    for x1, y1, x2, y2 in np.asarray(segments).reshape(-1, 4).astype(float):
        if x2 == x1:
            continue
        m = (y2 - y1) / (x2 - x1)
        if abs(m) < cfg.min_abs_slope:
            continue
        length = np.hypot(x2 - x1, y2 - y1)
        if m < 0 and max(x1, x2) < width * 0.55:
            left.append((x1, y1, x2, y2, length))
        elif m > 0 and min(x1, x2) > width * 0.45:
            right.append((x1, y1, x2, y2, length))
    return left, right


def fit_lane(segs):
    """Length-weighted least-squares fit of x = a*y + b (stable for steep lines)."""
    if not segs:
        return None
    ys, xs, ws = [], [], []
    for x1, y1, x2, y2, L in segs:
        ys += [y1, y2]
        xs += [x1, x2]
        ws += [L, L]
    return np.polyfit(ys, xs, 1, w=ws)


@dataclass
class LaneDetector:
    cfg: LaneConfig = field(default_factory=LaneConfig)
    left: np.ndarray = None
    right: np.ndarray = None

    def _smooth(self, prev, new):
        if new is None:
            return prev
        if prev is None:
            return new
        a = self.cfg.smoothing
        return a * prev + (1 - a) * new

    def process(self, frame):
        h, w = frame.shape[:2]
        edges = preprocess(frame, self.cfg)
        masked, poly = roi_mask(edges, self.cfg)
        segs = cv2.HoughLinesP(masked, 1, np.pi / 180, self.cfg.hough_threshold,
                               minLineLength=self.cfg.min_line_len, maxLineGap=self.cfg.max_line_gap)
        l_segs, r_segs = split_by_slope(segs, w, self.cfg)
        fl, fr = fit_lane(l_segs), fit_lane(r_segs)
        self.left = self._smooth(self.left, fl)
        self.right = self._smooth(self.right, fr)
        info = {"left_found": fl is not None, "right_found": fr is not None,
                "offset_m": None, "warning": False}
        if self.left is not None and self.right is not None:
            yb = h - 1
            xl, xr = np.polyval(self.left, yb), np.polyval(self.right, yb)
            lane_px = max(xr - xl, 1)
            center_px = (xl + xr) / 2
            info["offset_m"] = (w / 2 - center_px) * self.cfg.lane_width_m / lane_px
            info["warning"] = abs(info["offset_m"]) > self.cfg.departure_warn_m
        return self.draw(frame, poly, info), info, masked

    def draw(self, frame, poly, info):
        h, w = frame.shape[:2]
        out = frame.copy()
        y_top, y_bot = int(self.cfg.y_top_frac * h), h - 1
        overlay = out.copy()
        if self.left is not None and self.right is not None:
            pts = np.array([[np.polyval(self.left, y_bot), y_bot], [np.polyval(self.left, y_top), y_top],
                            [np.polyval(self.right, y_top), y_top], [np.polyval(self.right, y_bot), y_bot]],
                           np.int32)
            color = (0, 0, 255) if info["warning"] else (0, 200, 0)
            cv2.fillPoly(overlay, [pts], color)
            out = cv2.addWeighted(overlay, 0.3, out, 0.7, 0)
        for fit in (self.left, self.right):
            if fit is not None:
                p1 = (int(np.polyval(fit, y_bot)), y_bot)
                p2 = (int(np.polyval(fit, y_top)), y_top)
                cv2.line(out, p1, p2, (0, 255, 255), 6)
        cv2.polylines(out, poly, True, (255, 128, 0), 1)
        if info["offset_m"] is not None:
            side = "left" if info["offset_m"] < 0 else "right"
            txt = f"offset {abs(info['offset_m']):.2f} m {side} of center"
            cv2.putText(out, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            if info["warning"]:
                cv2.putText(out, "LANE DEPARTURE WARNING", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (0, 0, 255), 3)
        return out
