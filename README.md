# Ring-Road Lane & Lane-Departure Detector

A classical, explainable lane-marking detector for Cairo Ring-Road-style dashcam footage. Every step is a fixed, inspectable operation (no black-box CNN), so a regulator could audit it line by line. It also estimates the car's distance from the lane center and raises a lane-departure warning.

![demo](results/demo.jpg)

*Left: day clip, car centred. Right: night clip, car drifting left, so the warning fires.*

## Result
Both lane lines found in 150/150 day frames and 150/150 night frames · mean lane-center offset error 0.08 m (day) / 0.08 m (night) against the synthetic ground truth.

## Pipeline
1. Grayscale → **CLAHE** (helps night footage) → Gaussian blur → **Canny**.
2. **Trapezoidal ROI mask** keeps only the road in front of the car.
3. **HoughLinesP** finds line segments.
4. **Slope-based split**: negative slope on the left half = left lane, positive slope on the right half = right lane; near-horizontal segments are rejected.
5. Length-weighted least-squares fit of `x = a·y + b` for each lane.
6. **Temporal smoothing**: exponential moving average across frames, which also covers gaps in dashed markings.
7. Stretch goal: **lane-departure warning** from the offset of the image center to the lane center, converted to metres using a 3.6 m lane width.

## How to run
```bash
git clone https://github.com/<username>/lane-detector
cd lane-detector
pip install -r requirements.txt
python samples/make_samples.py                     # renders samples/day.mp4 and samples/night.mp4
python detect_lanes.py --input samples/day.mp4 --output results/day_out.mp4
python detect_lanes.py --input samples/night.mp4 --output results/night_out.mp4
```
Single images work too: `python detect_lanes.py --input frame.jpg --output out.jpg`. All thresholds live in `LaneConfig` in `src/lanes.py`.

## Project structure
```
detect_lanes.py          CLI: annotated video + detection-rate report
src/lanes.py             LaneConfig, preprocessing, ROI, Hough, slope split, smoothing, drawing
samples/make_samples.py  synthetic day/night dashcam clips with lateral drift
```

## Using real footage
Use your own dashcam clips or a public lane dataset (search "lane detection dataset" on Kaggle, e.g. TuSimple or CULane). Adjust `LaneConfig.roi` to your camera's mounting height. Report the detection rate on day and night clips separately.

## What I learned
Fitting `x` as a function of `y` instead of `y = mx + c` avoids the infinite-slope problem for near-vertical lanes. A simple moving average was enough to make dashed markings look continuous, but it adds a few frames of lag, which shows up as most of the remaining offset error.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
