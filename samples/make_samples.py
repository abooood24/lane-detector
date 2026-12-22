"""Render synthetic dashcam clips (day + night) of a two-lane road with dashed markings.

The car drifts sideways during the clip so the lane-departure warning triggers.
Replace with real dashcam footage (e.g. a Kaggle lane-detection dataset) for the project.
"""
from pathlib import Path
import numpy as np
import cv2

OUT = Path(__file__).parent
W, H, FPS, N = 960, 540, 25, 150
rng = np.random.default_rng(3)


def render(t, night):
    horizon = int(0.6 * H)
    sky = (60, 40, 20) if night else (235, 206, 135)
    road = (40, 40, 40) if night else (95, 95, 100)
    grass = (20, 35, 20) if night else (60, 140, 70)
    img = np.zeros((H, W, 3), np.uint8)
    img[:horizon] = sky
    img[horizon:] = grass
    drift = 110 * np.sin(2 * np.pi * t / N)  # lateral position of the car (px at bottom)
    vp = np.array([W / 2 - drift * 0.15, horizon])  # vanishing point

    def x_at(x_bottom, y):  # line from (x_bottom, H) to vanishing point
        a = (y - vp[1]) / (H - vp[1])
        return vp[0] + a * (x_bottom - vp[0])

    lane_w = 520
    cx = W / 2 - drift
    edges_x = [cx - lane_w * 1.5, cx - lane_w / 2, cx + lane_w / 2, cx + lane_w * 1.5]
    road_poly = np.array([[x_at(edges_x[0] - 40, H), H], [vp[0] - 2, horizon + 2],
                          [vp[0] + 2, horizon + 2], [x_at(edges_x[3] + 40, H), H]], np.int32)
    cv2.fillPoly(img, [road_poly], road)
    paint = (150, 150, 150) if night else (240, 240, 240)
    yellow = (60, 150, 170) if night else (40, 200, 230)
    for i, xb in enumerate(edges_x):
        solid = i in (0, 3)
        col = yellow if i == 0 else paint
        # draw in depth slices so dashes move towards the camera
        for k in range(40):
            z0, z1 = k / 40, (k + 1) / 40  # 0 = bottom, 1 = horizon in perspective space
            phase = ((k + t * 0.8) % 4) < 2
            if not solid and not phase:
                continue
            y0 = H - (H - horizon) * (1 - (1 - z0) ** 2)
            y1 = H - (H - horizon) * (1 - (1 - z1) ** 2)
            th = max(1, int(14 * (1 - z0)))
            cv2.line(img, (int(x_at(xb, y0)), int(y0)), (int(x_at(xb, y1)), int(y1)), col, th)
    if night:
        # headlight cone
        yy, xx = np.mgrid[0:H, 0:W]
        cone = np.clip(1.2 - np.abs(xx - W / 2) / (W * 0.6) - (H - yy) / (H * 0.7), 0.15, 1.0)
        img = (img * cone[..., None]).astype(np.uint8)
    noise = rng.normal(0, 10 if night else 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    for name, night in (("day", False), ("night", True)):
        vw = cv2.VideoWriter(str(OUT / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for t in range(N):
            vw.write(render(t, night))
        vw.release()
    print("wrote samples/day.mp4 and samples/night.mp4")
