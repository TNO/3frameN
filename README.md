# 3FN: Moving Object Detection Using Three Frames

A minimal Python implementation demonstrating the **3FN** for moving-object detection in video.

This repository illustrates how temporal information from three video frames can be used to identify moving objects while suppressing background noise. It is a demonstration of the core method, **not a complete video detection pipeline**.

## Overview

The 3FN method compares three frames:

- A previous frame
- A middle (reference) frame
- A subsequent frame

Temporal differences are combined and normalized by a noise estimate derived from the previous and subsequent frames. The result is thresholded and processed to produce bounding boxes around potential moving objects.

**Assumption:** The camera is stationary. Camera movement, lighting changes, and dynamic backgrounds may affect performance.

## Method

### 1. Select three frames

The selected frame indices are:

$[
t-(\delta+1),\quad t,\quad t+(\delta+1)
]$

Here `t` is the zero-based index of the reference frame and `delta` controls the temporal spacing.

| `delta` | Selected indices when `t = 10` |
| --- | --- |
| 0 | 9, 10, 11 |
| 1 | 8, 10, 12 |
| 4 | 5, 10, 15 |
| 9 | 0, 10, 20 |

A larger `delta` can make slower motion more apparent, but may also increase differences caused by object displacement or changes in the scene.

### 2. Compute temporal differences

For grayscale frames, the algorithm calculates:

$[
D_1 = |I_{t-(\delta+1)} - I_t|
]$

$[
D_2 = |I_{t+(\delta+1)} - I_t|
]$

$[
N = |I_{t-(\delta+1)} - I_{t+(\delta+1)}|
]$

### 3. Suppress noise

The noise difference is spatially dilated. The two temporal differences are combined and normalized:

$[
S = \frac{\sqrt{D_1 D_2}}{\operatorname{dilate}(N)+1}
]$

This emphasizes changes occurring in both comparisons while suppressing responses associated with the estimated noise.

### 4. Extract detections

The response is:

1. Thresholded into a binary mask.
2. Processed using dilation and erosion.
3. Analyzed with connected-component labeling.
4. Converted into bounding boxes for potential moving objects.

Small components are excluded in the detection function; the example additionally applies area filtering.

## Installation

Requires Python 3 and these packages:

```bash
pip install numpy opencv-python matplotlib
```

## Usage

### 1. Provide your own video

**No test videos are distributed with this repository.** Use a local video, preferably recorded with a stationary camera, and update the example path in `00_3FN.py`:

```python
video_path = "path_to_your_video.mp4"
```

### 2. Select three frames

```python
frames = get_three_frames(
    video_path,
    center_frame_idx=9,
    delta=4,
)
```

This selects zero-based frame indices **4, 9, and 14**. The video must contain all three frames.

### 3. Run the detector on this triplet

```python
detections, frame = detect(frames)
```

Each detection is a dictionary containing:

- `bbox`: `[x, y, width, height]`
- `area`: connected-component area in pixels

The example filters detections by area:

```python
detections_filtered = [
    d for d in detections
    if 10 <= d["area"] <= 10000
]
```

### 4. Visualize the results

```python
plot_middle_frame_with_detections(frames, detections_filtered)
```

The middle frame is displayed with red bounding boxes around the detected regions.

### 5. Run the provided example

After editing the video path, run:

```bash
python 00_3FN.py
```

The example displays the selected frames and the detections on the middle frame.

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `threshold` | `2` | Threshold for the normalized temporal response |
| `n_dilation_noise` | `15` | Dilation iterations for the noise estimate |
| `n_dilation_bin` | `3` | Dilation iterations for the binary mask |
| `n_erode_bin` | `2` | Erosion iterations for the binary mask |

These values are illustrative and may need tuning for different videos, object sizes, and motion patterns.

## Extending the method to full videos

**The supplied script only processes one set of three frames.** It does not automatically detect objects throughout a video.

To build a complete video detector:

1. Open the video and determine its frame count.
2. Iterate over valid reference-frame indices, avoiding indices too close to the beginning or end for the selected `delta`.
3. For each reference frame, obtain the previous, middle, and next frames.
4. Apply `detect(frames)` to each triplet.
5. Store, display, or export detections with their reference-frame indices.
6. Optionally add temporal tracking, further filtering, and video output.

For efficiency, consider sequential frame reading or a frame buffer instead of reopening and seeking through the video for each triplet.

## Disclaimer

This repository provides a minimal implementation of the 3FN method for research and educational purposes. It is not intended as a validated or production-ready detection system. The software is provided "AS IS", without warranties or conditions of any kind, as specified in the Apache License 2.0.

## License

This project is licensed under the Apache License, Version 2.0. See the `LICENSE` file for details.
