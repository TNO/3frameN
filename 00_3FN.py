import cv2
import numpy as np
import matplotlib.patches as patches


def get_three_frames(video_path, center_frame_idx, delta=0):
    """
    Returns three frames from a video based on delta.

    Parameters
    ----------
    video_path : str
        Path to the video file
    center_frame_idx : int
        Index of the center frame (0-based)
    delta : int
        Temporal offset:
        - delta  -> [center-(delta+1), center, center+(delta+1)]

    Returns
    -------
    frames : list of np.ndarray
        List of 3 OpenCV frames (BGR)
    """

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError("Cannot open video file")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))


    offset = delta + 1
    frame_indices = [
        center_frame_idx - offset,
        center_frame_idx,
        center_frame_idx + offset,
    ]

    # Safety check
    for idx in frame_indices:
        if idx < 0 or idx >= total_frames:
            cap.release()
            raise ValueError(
                f"Requested frame index {idx} is out of bounds "
                f"(video has {total_frames} frames)"
            )

    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            cap.release()
            raise IOError(f"Failed to read frame {idx}")
        frames.append(frame)

    cap.release()
    return frames


def detect(frames, threshold = 2, n_dilation_noise = 15, n_dilation_bin = 3, n_erode_bin = 2):
    """
    MOD_3FN  3FN moving object detection function

    Args:
        frames: list of three frames
        threshold: threshold for detection
        n_dilation_noise: number of dilation noise to apply
        n_dilation_bin: number of dilation bin
        n_erode_bin: number of erosion bin

    """

    # check number of frames, that should be 3
    assert len(frames) == 3, 'Number of frames should be 3'

    # select frames
    frame0 = frames[1]
    frameprev = frames[0]
    framenext = frames[2]

    # Assumes steady camera
    if len(frame0.shape) == 3:  # RGB data to gray if needed
        frame0 = cv2.cvtColor(frame0, cv2.COLOR_RGB2GRAY)
        frameprev = cv2.cvtColor(frameprev, cv2.COLOR_RGB2GRAY)
        framenext = cv2.cvtColor(framenext, cv2.COLOR_RGB2GRAY)


    frame0 = frame0.astype(np.float32, copy=False)
    frameprev = frameprev.astype(np.float32, copy=False)
    framenext = framenext.astype(np.float32, copy=False)

    d1 = cv2.subtract(frameprev, frame0)    # difference between previous and middle frame
    d2 = cv2.subtract(framenext, frame0)    # difference between middle and next frame
    noise1 = cv2.subtract(frameprev, framenext)     # use difference between previous and next frame to calculate noise

    # calculate absolute difference
    d1 = cv2.absdiff(d1, 0)
    d2 = cv2.absdiff(d2, 0)
    noise1 = cv2.absdiff(noise1, 0)

    # dilate noise difference for n_dilations_noise iterations
    kernel = np.ones((3, 3), np.uint8)
    cv2.dilate(noise1, kernel, noise1, iterations=n_dilation_noise)
    noise1 = cv2.add(noise1, 1)

    # squareroot of d1*d1 and then divided by noise (to remove noise influence)
    d1 = cv2.multiply(d1, d2)
    d1 = cv2.sqrt(d1)
    d1 = cv2.divide(d1, noise1)

    # apply threshold for signal and dilate and erode to enhance it
    thr = cv2.threshold(d1, threshold, 1, cv2.THRESH_BINARY)[1]
    dif_bin = cv2.convertScaleAbs(thr, 0, 1)
    kernel = np.ones((3, 3), np.uint8)
    cv2.dilate(dif_bin, kernel, dif_bin, iterations=n_dilation_bin)
    cv2.erode(dif_bin, kernel, dif_bin, iterations=n_erode_bin)

    # label regions
    cc = cv2.connectedComponentsWithStats(dif_bin, connectivity=8)
    nb_components, output, stats, centroids = cc

    detections = []
    for idx, s in enumerate(stats[1:]):
        if int(s[4]) > 5:
            bbox = s[:4].tolist()
            detections.append({
                'bbox': bbox,
                'area': int(s[4]),
            })

    return detections, frame0


def plot_middle_frame_with_detections(frames, detections):
    """
    frames: list of 3 OpenCV images (BGR)
    detections: list of (x, y, w, h)
    """
    middle_frame = frames[1]

    # Convert to RGB for matplotlib
    img_rgb = cv2.cvtColor(middle_frame, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img_rgb)

    for i, detection in enumerate(detections):
        x, y, w, h = detection['bbox']
    # for i, (x, y, w, h) in enumerate(detections):
        rect = patches.Rectangle(
            (x, y),
            w,
            h,
            linewidth=2,
            edgecolor="red",
            facecolor="none"
        )
        ax.add_patch(rect)

    ax.set_title("Middle frame with detections")
    ax.axis("off")
    plt.tight_layout()
    plt.show()



if __name__ == '__main__':
    # Example usage
    video_path = "path_to_your_video.mp4"


    # Example below is for one set of 3 frames, need to loop over frames the assess the entire video
    # center_frame_idx now indicates which frame is to be used as middle frame and delta indicates to which adjacent
    # frames the middle frame should be compared [center-(delta+1), center, center+(delta+1)]. So, with delta=0 we
    # take middle_frame - 1, middle_frame, middle_frame + 1
    frames = get_three_frames(video_path, center_frame_idx=9, delta=4)

    # Display the frames
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 4))
    for i, frame in enumerate(frames):
        plt.subplot(1, 3, i + 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        plt.imshow(frame_rgb)
        plt.title(f"Frame {i}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    # get 3FN detections
    dets, frame = detect(frames)
    # we filtered out bboxes with areas smaller than 10 pixels and larger than 10000
    detections_conf = [
        d for d in dets
        if 10 <= d["area"] <= 10000
    ]

    # plot detections on frame
    plot_middle_frame_with_detections(frames, detections_conf)

