


"""
=============================================================
  BODY TRACKER - PHASE 1
  Bounding Box + Skeleton + Joint Angles
  Uses: MediaPipe Pose + OpenCV
=============================================================

INSTALL DEPENDENCIES:
    pip install mediapipe opencv-python numpy

RUN:
    python body_tracker_phase1.py

CONTROLS:
    Q  - Quit
    S  - Save screenshot
=============================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import os

# ─────────────────────────────────────────
#  MEDIAPIPE SETUP
# ─────────────────────────────────────────
mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

# ─────────────────────────────────────────
#  ANGLE CALCULATOR
# ─────────────────────────────────────────
def calculate_angle(a, b, c):
    """
    Calculate the angle at point B formed by A-B-C.
    Points are (x, y) tuples.
    Returns angle in degrees (0–180).
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle  = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return round(angle, 1)


# ─────────────────────────────────────────
#  LANDMARK HELPER
# ─────────────────────────────────────────
def get_landmark(landmarks, idx, w, h):
    """Return (x_px, y_px) for a landmark index."""
    lm = landmarks[idx]
    return int(lm.x * w), int(lm.y * h)


# ─────────────────────────────────────────
#  BOUNDING BOX FROM LANDMARKS
# ─────────────────────────────────────────
def get_bounding_box(landmarks, w, h, padding=20):
    """
    Compute axis-aligned bounding box around all visible landmarks.
    Returns (x1, y1, x2, y2) or None if no landmarks.
    """
    xs, ys = [], []
    for lm in landmarks:
        if lm.visibility > 0.3:          # only confident detections
            xs.append(int(lm.x * w))
            ys.append(int(lm.y * h))

    if not xs:
        return None

    x1 = max(0,     min(xs) - padding)
    y1 = max(0,     min(ys) - padding)
    x2 = min(w - 1, max(xs) + padding)
    y2 = min(h - 1, max(ys) + padding)
    return x1, y1, x2, y2


# ─────────────────────────────────────────
#  DRAW ANGLE LABEL ON FRAME
# ─────────────────────────────────────────
def draw_angle(frame, point, angle, label=""):
    x, y = point
    text = f"{label}{angle}°" if label else f"{angle}°"

    # Background pill
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x - 4, y - th - 6), (x + tw + 4, y + 4),
                  (20, 20, 20), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 200), 1, cv2.LINE_AA)


# ─────────────────────────────────────────
#  CUSTOM LANDMARK DRAWING (colored dots)
# ─────────────────────────────────────────
JOINT_COLOR  = (0, 255, 180)   # cyan-green joints
BONE_COLOR   = (255, 255, 255) # white bones
FACE_COLOR   = (180, 180, 255) # soft lavender for face points
BOX_COLOR    = (0, 220, 255)   # bounding box
ANGLE_JOINTS = {                # joints to show angles at
    # name : (landmark_A, landmark_B [vertex], landmark_C)
    "L Knee"  : (mp_pose.PoseLandmark.LEFT_HIP,
                 mp_pose.PoseLandmark.LEFT_KNEE,
                 mp_pose.PoseLandmark.LEFT_ANKLE),
    "R Knee"  : (mp_pose.PoseLandmark.RIGHT_HIP,
                 mp_pose.PoseLandmark.RIGHT_KNEE,
                 mp_pose.PoseLandmark.RIGHT_ANKLE),
    "L Hip"   : (mp_pose.PoseLandmark.LEFT_SHOULDER,
                 mp_pose.PoseLandmark.LEFT_HIP,
                 mp_pose.PoseLandmark.LEFT_KNEE),
    "R Hip"   : (mp_pose.PoseLandmark.RIGHT_SHOULDER,
                 mp_pose.PoseLandmark.RIGHT_HIP,
                 mp_pose.PoseLandmark.RIGHT_KNEE),
    "L Elbow" : (mp_pose.PoseLandmark.LEFT_SHOULDER,
                 mp_pose.PoseLandmark.LEFT_ELBOW,
                 mp_pose.PoseLandmark.LEFT_WRIST),
    "R Elbow" : (mp_pose.PoseLandmark.RIGHT_SHOULDER,
                 mp_pose.PoseLandmark.RIGHT_ELBOW,
                 mp_pose.PoseLandmark.RIGHT_WRIST),
}


# ─────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)           # 0 = default webcam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = time.time()
    screenshot_count = 0

    with mp_pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
        model_complexity=1,              # 0=fast, 1=balanced, 2=accurate
        smooth_landmarks=True,
    ) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("❌  Cannot read from webcam.")
                break

            h, w = frame.shape[:2]

            # ── MediaPipe inference ──────────────────────────
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = pose.process(rgb)
            rgb.flags.writeable = True

            # ── Dark overlay for style ───────────────────────
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
            frame = cv2.addWeighted(frame, 0.85, overlay, 0.15, 0)

            if result.pose_landmarks:
                lms = result.pose_landmarks.landmark

                # ── 1. Draw skeleton (built-in style) ─────────
                mp_drawing.draw_landmarks(
                    frame,
                    result.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing.DrawingSpec(
                        color=JOINT_COLOR, thickness=3, circle_radius=4),
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=BONE_COLOR, thickness=2),
                )

                # ── 2. Bounding box ───────────────────────────
                box = get_bounding_box(lms, w, h, padding=25)
                if box:
                    x1, y1, x2, y2 = box
                    # Glowing box: thick dark + thin bright
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 80, 80), 6)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
                    cv2.putText(frame, "PERSON", (x1 + 6, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                BOX_COLOR, 2, cv2.LINE_AA)

                # ── 3. Joint angles ───────────────────────────
                for label, (a_idx, b_idx, c_idx) in ANGLE_JOINTS.items():
                    a = get_landmark(lms, a_idx.value, w, h)
                    b = get_landmark(lms, b_idx.value, w, h)
                    c = get_landmark(lms, c_idx.value, w, h)

                    # Only draw if all three landmarks are visible
                    vis_a = lms[a_idx.value].visibility
                    vis_b = lms[b_idx.value].visibility
                    vis_c = lms[c_idx.value].visibility
                    if min(vis_a, vis_b, vis_c) > 0.4:
                        angle = calculate_angle(a, b, c)
                        draw_angle(frame, b, angle, label + ": ")

            # ── FPS counter ───────────────────────────────────
            now  = time.time()
            fps  = 1.0 / (now - prev_time + 1e-9)
            prev_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (14, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (200, 200, 200), 2, cv2.LINE_AA)

            # ── Status hint ───────────────────────────────────
            status = "✓ BODY DETECTED" if result.pose_landmarks else "⚠ NO BODY FOUND"
            color  = (0, 255, 120) if result.pose_landmarks else (0, 80, 255)
            cv2.putText(frame, status, (14, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

            cv2.putText(frame, "Q: Quit   S: Screenshot", (14, h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)

            # ── Show frame ────────────────────────────────────
            cv2.imshow("Body Tracker — Phase 1", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                fname = f"screenshot_{screenshot_count:03d}.jpg"
                cv2.imwrite(fname, frame)
                print(f"📸  Saved {fname}")
                screenshot_count += 1

    cap.release()
    cv2.destroyAllWindows()
    print("👋  Body Tracker closed.")


if __name__ == "__main__":
    main()