"""
ar_interactive.py

Desktop AR-style viewer with interaction for YOLO detections.

- Loads the YOLO-annotated video (from Colab).
- Loads detections.json containing bounding boxes and labels per frame.
- Plays the video frame-by-frame.
- Lets the user click on detected objects to see additional information
  via an on-screen augmented overlay.

Controls:
- Left mouse click on a box: show info overlay for that object.
- 'q' key: quit application.
"""

import cv2
import json
from pathlib import Path

# -----------------------------
# CONFIGURATION
# -----------------------------

# Paths to the files you downloaded from Colab
VIDEO_PATH = Path("annotated_video.mp4")
DETECTIONS_JSON = Path("detections.json")

# -----------------------------
# LOAD DETECTIONS METADATA
# -----------------------------

def load_detections(json_path):
    """
    Load the detections.json file created in Colab.

    Returns a dictionary:
        {
          frame_index (int): [ {bbox, label, confidence, ...}, ... ],
          ...
        }
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    frame_dict = {}
    for frame_item in data:
        frame_index = frame_item["frame"]
        frame_dict[frame_index] = frame_item["detections"]
    return frame_dict

detections_by_frame = load_detections(DETECTIONS_JSON)

# -----------------------------
# INTERACTION STATE
# -----------------------------

# This will store info about the currently "selected" object (if any)
selected_info = None

def point_in_box(x, y, box):
    """
    Utility to check if the point (x, y) lies inside bounding box.

    box is [x1, y1, x2, y2].
    """
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2

def mouse_callback(event, x, y, flags, param):
    """
    Mouse event callback for the OpenCV window.
    Triggered on mouse actions; used to detect clicks on objects.

    param: dictionary that includes current frame index and detections.
    """
    global selected_info

    # Only react to left-button click
    if event == cv2.EVENT_LBUTTONDOWN:
        frame_idx = param["frame_idx"]
        dets = detections_by_frame.get(frame_idx, [])

        # Check each detection to see if the click is inside a bounding box
        for det in dets:
            bbox = det["bbox"]
            if point_in_box(x, y, bbox):
                # Save information about this selected object
                selected_info = {
                    "label": det["label"],
                    "confidence": det["confidence"],
                    "bbox": bbox,
                    "frame": frame_idx
                }
                print(f"Selected object on frame {frame_idx}: {selected_info}")
                break

# -----------------------------
# MAIN VIEWER LOOP
# -----------------------------

def main():
    global selected_info

    # Open the annotated video
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    # Create named window and set mouse callback
    window_name = "YOLO AR Interactive"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Param dict passed to callback so it knows which frame we're on
    callback_param = {"frame_idx": 0}
    cv2.setMouseCallback(window_name, mouse_callback, callback_param)

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            # Loop the video when it ends
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_idx = 0
            continue

        # Update the current frame index for the mouse callback
        callback_param["frame_idx"] = frame_idx

        # Get detections for this frame (if any)
        dets = detections_by_frame.get(frame_idx, [])

        # Draw a thin box around each detected object (to show clickable regions)
        for det in dets:
            x1, y1, x2, y2 = det["bbox"]
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 1)

        # If an object is selected, draw an overlay panel with information
        if selected_info and selected_info["frame"] == frame_idx:
            x1, y1, x2, y2 = map(int, selected_info["bbox"])

            # Draw a thicker rectangle to highlight selected object
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

            # Compose text lines for the overlay
            text_lines = [
                f"Object: {selected_info['label']}",
                f"Conf: {selected_info['confidence']:.2f}",
                "Info: Example AR overlay"
            ]

            # Draw a semi-transparent panel in the top-left corner
            overlay = frame.copy()
            panel_w, panel_h = 320, 90
            cv2.rectangle(
                overlay,
                (10, 10),
                (10 + panel_w, 10 + panel_h),
                (0, 0, 0),
                thickness=-1,
            )
            alpha = 0.5  # transparency factor
            frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

            # Put text on the panel
            y0 = 35
            for line in text_lines:
                cv2.putText(
                    frame,
                    line,
                    (20, y0),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                y0 += 25

        # Render instructions text on every frame
        hud_text = "Click on a box to see info  |  Press 'q' to quit"
        cv2.putText(
            frame,
            hud_text,
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Show the frame
        cv2.imshow(window_name, frame)

        # Wait for 25 ms, check for 'q' key
        key = cv2.waitKey(25) & 0xFF
        if key == ord("q"):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()