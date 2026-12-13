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

# Team ID:          <  >
# Author List:      < Shivam Kaware, Janhavi Ladda, Nikunj Jakhotiya, Arun Sharma >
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

_NV_REF_Y = 300
_NV_PREV_WHITE_X = None
_NV_PREV_YELLOW_X = None
_NV_PREV_LANE = LANE_UNKNOWN


def _nv_masks(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, np.array([20, 150, 150], np.uint8),
                         np.array([40, 255, 255], np.uint8))
    white = cv2.inRange(hsv, np.array([0, 0, 170], np.uint8),
                        np.array([179, 105, 255], np.uint8))
    k = np.ones((3, 3), np.uint8)
    return (cv2.morphologyEx(yellow, cv2.MORPH_OPEN, k),
            cv2.morphologyEx(white, cv2.MORPH_OPEN, k))


def _nv_groups(mask, y, min_len=3):
    xs = np.where(mask[y] > 0)[0]
    if len(xs) == 0:
        return []
    pieces = np.split(xs, np.where(np.diff(xs) > 1)[0] + 1)
    return [(int(g[0]), int(g[-1])) for g in pieces if len(g) >= min_len]


def _nv_yellow_x(mask, prev_x, w):
    candidates = []
    for y in range(_NV_REF_Y - 18, _NV_REF_Y + 19, 2):
        for a, b in _nv_groups(mask, y, 6):
            candidates.append((0.5 * (a + b), y, b - a + 1))
    if not candidates:
        return None
    if prev_x is not None:
        near = [c for c in candidates if abs(c[0] - prev_x) <= 90]
        if near:
            candidates = near
    candidates.sort(key=lambda c: (abs(c[1] - _NV_REF_Y), -c[2]))
    return float(candidates[0][0])


def _nv_white_x(mask, prev_x, w):
    pts = []
    for y in range(_NV_REF_Y - 35, _NV_REF_Y + 36, 2):
        for a, b in _nv_groups(mask, y, 3):
            cx = 0.5 * (a + b)
            if 25 <= cx <= w - 25 and (b - a + 1) >= 4:
                pts.append((cx, float(y), b - a + 1))
    if not pts:
        return None
    if prev_x is not None:
        near = [p for p in pts if abs(p[0] - prev_x) <= 75]
        if near:
            pts = near
    exact = [p for p in pts if abs(p[1] - _NV_REF_Y) < 0.5]
    if exact:
        exact.sort(key=lambda p: p[2], reverse=True)
        return float(exact[0][0])
    if len(pts) < 3:
        return None
    arr = np.asarray([[p[1], p[0]] for p in pts], dtype=np.float64)
    deg = 2 if len(arr) >= 6 else 1
    try:
        coef = np.polyfit(arr[:, 0], arr[:, 1], deg)
    except Exception:
        return None
    x = float(np.polyval(coef, _NV_REF_Y))
    if not (0 <= x < w):
        return None
    if prev_x is not None and abs(x - prev_x) > 85:
        return None
    return x


def _nv_first_white(mask, yellow_x, w):
    roi = mask.copy()
    roi[:145, :] = 0
    roi[390:, :] = 0
    n, labels, stats, cents = cv2.connectedComponentsWithStats(roi, 8)
    side = 1 if yellow_x < 320 else -1
    cand = []
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        cx, cy = cents[i]
        if 20 <= area <= 1000 and hh >= 4 and 150 <= cy <= 350:
            if (cx - 320) * side > 10:
                cand.append((float(cx), float(cy), float(area)))
    if len(cand) < 3:
        return None
    arr = np.asarray([[c[1], c[0]] for c in cand], dtype=np.float64)
    use = np.ones(len(arr), dtype=bool)
    for _ in range(3):
        idx = np.where(use)[0]
        if len(idx) < 3:
            break
        deg = 2 if len(idx) >= 5 else 1
        try:
            co = np.polyfit(arr[idx, 0], arr[idx, 1], deg)
        except Exception:
            return None
        r = np.abs(arr[:, 1] - np.polyval(co, arr[:, 0]))
        lim = max(14.0, 2.5 * float(np.median(r[use])))
        use = r <= lim
    idx = np.where(use)[0]
    if len(idx) < 3:
        return None
    deg = 2 if len(idx) >= 5 else 1
    co = np.polyfit(arr[idx, 0], arr[idx, 1], deg)
    x = float(np.polyval(co, _NV_REF_Y))
    return x if 0 <= x < w else None


def detect_lane(frame):
    global _NV_PREV_WHITE_X, _NV_PREV_YELLOW_X, _NV_PREV_LANE
    h, w = frame.shape[:2]
    if h < 100 or w < 100:
        return {"center_x": -1, "lane": LANE_UNKNOWN}

    yellow, white = _nv_masks(frame)
    yx = _nv_yellow_x(yellow, _NV_PREV_YELLOW_X, w)
    wx = _nv_white_x(white, _NV_PREV_WHITE_X, w)

    if yx is None:
        yx = _nv_yellow_x(yellow, None, w)
    if wx is None and yx is not None:
        wx = _nv_first_white(white, yx, w)

    if yx is None or wx is None:
        if _NV_PREV_WHITE_X is not None and _NV_PREV_YELLOW_X is not None:
            return {"center_x": int(round((_NV_PREV_WHITE_X + _NV_PREV_YELLOW_X) * 0.5)),
                    "lane": _NV_PREV_LANE}
        return {"center_x": -1, "lane": LANE_UNKNOWN}

    if wx > 328:
        lane = LANE_LEFT
    elif wx < 312:
        lane = LANE_RIGHT
    else:
        lane = _NV_PREV_LANE if _NV_PREV_LANE != LANE_UNKNOWN else (
            LANE_LEFT if yx < 320 else LANE_RIGHT)

    center_x = int(round((yx + wx) * 0.5))
    if not (0 <= center_x < w):
        return {"center_x": -1, "lane": LANE_UNKNOWN}

    _NV_PREV_WHITE_X = float(wx)
    _NV_PREV_YELLOW_X = float(yx)
    _NV_PREV_LANE = lane
    return {"center_x": center_x, "lane": lane}

##############################################################

# ------------------------------------------------------------------
# Add any helper functions and global variables you need below this
# comment, and keep them ABOVE the "END OF YOUR IMPLEMENTATION" line.
# They must be called from detect_lane() - the evaluation script only
# ever calls that one function. List them in the file header too.
# ------------------------------------------------------------------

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
