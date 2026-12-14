'''
*****************************************************************************************
*
*  ===============================================
*     Niti Vahan (NV) Theme of eYRC 2026-27
*  ===============================================
*
*  This script is intended for implementation of Task 1C of Niti Vahan (NV) Theme.
*
*  Filename:         lane_detection.py
*  Created:          2026
*  Last Modified:
*  Author:           e-Yantra Team
*
*  You are ONLY allowed to write your code inside the block marked
*  "ADD YOUR IMPLEMENTATION HERE". Do not change anything outside it - the
*  evaluation script relies on the rest of this file staying as it is.
*
*****************************************************************************************
'''

# Team ID:          < Team-ID >
# Author List:      < Names of the team members who worked on this file, comma separated >
# Filename:         lane_detection.py
# Functions:        detect_lane
# Global variables: < List any global variables you add, "None" if you add none >


####################### IMPORT MODULES #######################
import argparse
import json
import os

import cv2
import numpy as np
##############################################################

# The only three values "lane" is allowed to take.
LANE_LEFT = "left"
LANE_RIGHT = "right"
LANE_UNKNOWN = "unknown"
VALID_LANES = (LANE_LEFT, LANE_RIGHT, LANE_UNKNOWN)


##############################################################
############### ADD YOUR IMPLEMENTATION HERE #################
##############################################################
# Global state for temporal smoothing across video frames
_PREV_CENTER_X = None


def _get_lane_mask(frame):
    """
    Extracts white and yellow lane markings using combined color thresholding
    across HLS and HSV color spaces, handling arena illumination variations.
    """
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 1. White markings: high lightness in HLS
    lower_white = np.array([0, 180, 0], dtype=np.uint8)
    upper_white = np.array([255, 255, 255], dtype=np.uint8)
    white_mask = cv2.inRange(hls, lower_white, upper_white)

    # 2. Yellow markings: distinctive hue and saturation in HSV
    lower_yellow = np.array([15, 60, 100], dtype=np.uint8)
    upper_yellow = np.array([35, 255, 255], dtype=np.uint8)
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # Combine both color masks
    combined_mask = cv2.bitwise_or(white_mask, yellow_mask)

    # Clean salt-and-pepper noise with a small morphological open/close
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    return clean_mask


def _filter_roi(binary_img):
    """
    Applies a trapezoidal region-of-interest (ROI) focusing strictly on the
    road surface ahead of the vehicle to discard arena borders and ceilings.
    """
    height, width = binary_img.shape[:2]
    roi_mask = np.zeros_like(binary_img)

    # Trapezoid covering the bottom 45% of the 640x480 frame
    vertices = np.array([[
        (int(width * 0.05), height),
        (int(width * 0.25), int(height * 0.55)),
        (int(width * 0.75), int(height * 0.55)),
        (int(width * 0.95), height)
    ]], dtype=np.int32)

    cv2.fillPoly(roi_mask, vertices, 255)
    return cv2.bitwise_and(binary_img, roi_mask)


def _extract_lane_x_intercepts(edges, width, height, eval_y):
    """
    Uses Probabilistic Hough Line Transform to identify line segments,
    clusters them into left and right boundaries by slope/position, and
    calculates their x-intercept at the bottom evaluation row (eval_y).
    """
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=25,
        minLineLength=25,
        maxLineGap=40
    )

    if lines is None:
        return None, None

    left_x_samples = []
    right_x_samples = []

    for line in lines:
        # Handles both shapes: (1, 4) and (4,)
        coords = line[0] if len(line.shape) > 1 and line.shape[0] == 1 else line
        x1, y1, x2, y2 = coords
        if x2 == x1:
            continue
        slope = (y2 - y1) / float(x2 - x1)

        # Ignore horizontal or nearly flat noise
        if abs(slope) < 0.35:
            continue

        # Solve for x at the target evaluation scanline: x = x1 + (eval_y - y1) / slope
        x_at_eval = x1 + (eval_y - y1) / slope

        # Separate by slope and relative frame partition
        if slope < 0 and x_at_eval < width * 0.65:
            left_x_samples.append(x_at_eval)
        elif slope > 0 and x_at_eval > width * 0.35:
            right_x_samples.append(x_at_eval)

    left_x = float(np.median(left_x_samples)) if left_x_samples else None
    right_x = float(np.median(right_x_samples)) if right_x_samples else None

    return left_x, right_x


def detect_lane(frame):
    '''
    Purpose:
    ---
    Detect the lane in a single frame and report where the centre of the lane
    is, and which of the two lanes the vehicle is currently in.
    '''
    global _PREV_CENTER_X

    height, width = frame.shape[:2]
    vehicle_center_x = width // 2  # Column 320 for 640x480 resolution
    eval_y = height - 20          # Bottom scanline for vehicle position

    center_x = -1
    lane = LANE_UNKNOWN

    # Step 1: Isolate lane markings
    mask = _get_lane_mask(frame)
    edges = cv2.Canny(mask, 50, 150)
    roi_edges = _filter_roi(edges)

    # Step 2: Identify boundary intercepts at the evaluation line
    left_x, right_x = _extract_lane_x_intercepts(roi_edges, width, height, eval_y)

    # Nominal lane width in arena camera pixels (~220px to 300px)
    nominal_lane_width = int(width * 0.42)

    # Step 3: Compute lane centre
    if left_x is not None and right_x is not None:
        center_x = int(round((left_x + right_x) / 2.0))
    elif left_x is not None:
        # Extrapolate center using left lane boundary
        center_x = int(round(left_x + (nominal_lane_width / 2.0)))
    elif right_x is not None:
        # Extrapolate center using right lane boundary
        center_x = int(round(right_x - (nominal_lane_width / 2.0)))
    else:
        # Fallback to temporal persistence if brief occlusion occurs
        if _PREV_CENTER_X is not None and 0 <= _PREV_CENTER_X < width:
            center_x = _PREV_CENTER_X

    # Clamp center_x within frame boundaries or mark unknown
    if 0 <= center_x < width:
        _PREV_CENTER_X = center_x
    else:
        center_x = -1

    # Step 4: Determine which lane the vehicle is currently occupying
    # On a dual-lane roadway, if the lane center is to the right of the
    # camera center, the vehicle is sitting in the left lane, and vice-versa.
    if center_x != -1:
        tolerance = 25  # Deadzone pixels around the exact center
        if vehicle_center_x < (center_x - tolerance):
            lane = LANE_LEFT
        elif vehicle_center_x > (center_x + tolerance):
            lane = LANE_RIGHT
        else:
            # If tracking lane-division markings directly, determine by center offset
            lane = LANE_LEFT if center_x >= vehicle_center_x else LANE_RIGHT

    return {"center_x": center_x, "lane": lane}
##############################################################
################ END OF YOUR IMPLEMENTATION ##################
##############################################################


#################### DO NOT EDIT BELOW THIS LINE ####################

def validate_result(result, frame_index):
    '''
    Purpose:
    ---
    Check that detect_lane() returned the expected structure and normalise it,
    so that a malformed return is reported here instead of silently scoring
    zero during evaluation.

    Input Arguments:
    ---
    `result` :          [ object ]      whatever detect_lane() returned
    `frame_index` :     [ int ]         index of the frame, used in error messages

    Returns:
    ---
    `clean` :           [ dict ]        {"center_x": int, "lane": str}
    '''
    where = "detect_lane() on frame {}".format(frame_index)

    if not isinstance(result, dict):
        raise TypeError("{} must return a dict, got {}".format(where, type(result).__name__))

    missing = {"center_x", "lane"} - set(result.keys())
    if missing:
        raise ValueError("{} is missing the key(s): {}".format(where, ", ".join(sorted(missing))))

    center_x = result["center_x"]
    if isinstance(center_x, bool) or not isinstance(center_x, (int, float, np.integer, np.floating)):
        raise TypeError("{} returned center_x of type {}, expected a number".format(
            where, type(center_x).__name__))
    center_x = int(round(float(center_x)))

    lane = result["lane"]
    if not isinstance(lane, str):
        raise TypeError("{} returned lane of type {}, expected a string".format(
            where, type(lane).__name__))
    lane = lane.strip().lower()
    if lane not in VALID_LANES:
        raise ValueError("{} returned lane = '{}', expected one of {}".format(
            where, result["lane"], ", ".join(VALID_LANES)))

    return {"center_x": center_x, "lane": lane}


def draw_overlay(frame, result):
    '''
    Purpose:
    ---
    Draw the detected lane centre and lane label on a copy of the frame.
    This is where display code belongs - never inside detect_lane().

    Input Arguments:
    ---
    `frame` :   [ numpy.ndarray ]   the frame that was passed to detect_lane()
    `result` :  [ dict ]            the validated result for that frame

    Returns:
    ---
    `canvas` :  [ numpy.ndarray ]   a copy of the frame with the overlay drawn
    '''
    canvas = frame.copy()
    height, width = canvas.shape[:2]

    # frame centre, for reference - roughly where the vehicle is pointing
    cv2.line(canvas, (width // 2, height), (width // 2, height - 40), (128, 128, 128), 1)

    center_x = result["center_x"]
    if 0 <= center_x < width:
        cv2.line(canvas, (center_x, height), (center_x, height // 2), (0, 0, 255), 2)
        cv2.circle(canvas, (center_x, height - 10), 5, (0, 0, 255), -1)

    label = "lane: {}   center_x: {}".format(result["lane"], center_x)
    cv2.putText(canvas, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return canvas


def process_video(video_path, show=False):
    '''
    Purpose:
    ---
    Read a video frame by frame, hand each frame to detect_lane() and collect
    the results.

    Input Arguments:
    ---
    `video_path` :  [ str ]     path to the video file
    `show` :        [ bool ]    if True, display the overlay while processing

    Returns:
    ---
    `results` :     [ list ]    one dict per frame:
                                {"frame": int, "center_x": int, "lane": str}
    '''
    if not os.path.isfile(video_path):
        raise FileNotFoundError("no such video file: {}".format(video_path))

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise IOError("OpenCV could not open the video: {}".format(video_path))

    window = "Task 1C - {}".format(os.path.basename(video_path))
    results = []
    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            # A copy is passed in, so anything drawn inside detect_lane() cannot
            # corrupt the frame used for display.
            result = validate_result(detect_lane(frame.copy()), frame_index)
            results.append({"frame": frame_index, **result})

            if show:
                cv2.imshow(window, draw_overlay(frame, result))
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break

            frame_index += 1
    finally:
        capture.release()
        if show:
            cv2.destroyAllWindows()

    if not results:
        raise IOError("no frames could be read from: {}".format(video_path))

    return results


def summarise(video_path, results):
    '''
    Purpose:
    ---
    Print a one-line-per-video summary, so you can see at a glance whether the
    detector is returning anything sensible.

    Input Arguments:
    ---
    `video_path` :  [ str ]     path to the video that was processed
    `results` :     [ list ]    output of process_video()

    Returns:
    ---
    None
    '''
    total = len(results)
    counts = {lane: 0 for lane in VALID_LANES}
    for entry in results:
        counts[entry["lane"]] += 1
    not_found = sum(1 for entry in results if entry["center_x"] < 0)

    print("{:<28} {:>5} frames | left {:>5} | right {:>5} | unknown {:>5} | no centre {:>5}".format(
        os.path.basename(video_path), total,
        counts[LANE_LEFT], counts[LANE_RIGHT], counts[LANE_UNKNOWN], not_found))


def expand_videos(paths):
    '''
    Purpose:
    ---
    Turn the command-line arguments into a list of video files, accepting a
    FOLDER as well as individual files.

    A folder is the portable way to say "all the clips": Windows shells do not
    expand `public/*.mp4` the way bash does - cmd and PowerShell hand the
    pattern through verbatim and the script would look for a file literally
    named "*.mp4". `python lane_detection.py public` behaves the same on every
    platform.

    Input Arguments:
    ---
    `paths` :   [ list ]    the raw command-line arguments

    Returns:
    ---
    `videos` :  [ list ]    paths to individual video files, folders expanded
    '''
    videos = []
    for raw in paths:
        if os.path.isdir(raw):
            found = sorted(f for f in os.listdir(raw) if f.lower().endswith(".mp4"))
            if not found:
                raise FileNotFoundError("no .mp4 files in the folder: {}".format(raw))
            videos.extend(os.path.join(raw, f) for f in found)
        else:
            videos.append(raw)
    return videos


def main():
    parser = argparse.ArgumentParser(
        description="Task 1C - run your lane detector over one or more videos.")
    parser.add_argument("videos", nargs="+",
                        help="video file(s), or a folder holding them "
                             "(e.g. 'public')")
    parser.add_argument("--show", action="store_true",
                        help="display the detection overlay while processing (press q to stop)")
    parser.add_argument("--out", metavar="FILE",
                        help="write the per-frame results to this JSON file")
    args = parser.parse_args()

    all_results = {}
    for video_path in expand_videos(args.videos):
        results = process_video(video_path, show=args.show)
        summarise(video_path, results)
        all_results[os.path.basename(video_path)] = results

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(all_results, handle, indent=2)
        print("\nresults written to {}".format(args.out))


if __name__ == "__main__":
    main()
