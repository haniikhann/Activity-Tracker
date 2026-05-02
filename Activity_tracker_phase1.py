"""
=============================================================
  BODY TRACKER - PHASE 1
  Activity Recognition: Standing | Sitting | Jumping
  Uses: MediaPipe Pose + OpenCV + NumPy
=============================================================

INSTALL:
    pip install mediapipe opencv-python numpy

RUN:
    python activity_tracker_phase2.py

HOW IT WORKS:
  Every activity is identified by a unique combination of
  joint angles measured from the skeleton:

  STANDING  → Both knees near-straight (>160°), hips upright
  SITTING   → Both knees bent (~70-110°), hips bent
  JUMPING   → Vertical hip velocity positive + knee extension
              OR both feet clearly above baseline

CONTROLS:
    Q  - Quit
    S  - Screenshot
    R  - Reset jump baseline
=============================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

# ─────────────────────────────────────────
#  MEDIAPIPE SETUP
# ─────────────────────────────────────────
mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# ─────────────────────────────────────────
#  COLORS  (BGR)
# ─────────────────────────────────────────
C_JOINT   = (0, 255, 180)
C_BONE    = (255, 255, 255)
C_BOX     = (0, 220, 255)
C_BLACK   = (0, 0, 0)

ACTIVITY_COLORS = {
    "STANDING": (0, 255, 140),    # green
    "SITTING" : (0, 180, 255),    # amber-blue
    "JUMPING" : (0, 80,  255),    # red-orange
    "UNKNOWN" : (120, 120, 120),  # gray
}

# ─────────────────────────────────────────
#  ANGLE HELPERS
# ─────────────────────────────────────────
def angle(a, b, c):
    """
    Angle at vertex B, given 3 (x,y) landmark objects.
    Returns degrees (0-180).
    """
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def px(lm, w, h):
    """Convert normalised landmark to pixel coords."""
    return int(lm.x * w), int(lm.y * h)


# ─────────────────────────────────────────
#  JOINT INDICES  (MediaPipe Pose)
# ─────────────────────────────────────────
L = mp_pose.PoseLandmark
HIP_L    = L.LEFT_HIP
HIP_R    = L.RIGHT_HIP
KNEE_L   = L.LEFT_KNEE
KNEE_R   = L.RIGHT_KNEE
ANKLE_L  = L.LEFT_ANKLE
ANKLE_R  = L.RIGHT_ANKLE
SHOULDER_L = L.LEFT_SHOULDER
SHOULDER_R = L.RIGHT_SHOULDER


# ─────────────────────────────────────────
#  ACTIVITY CLASSIFIER
# ─────────────────────────────────────────
class ActivityClassifier:
    """
    Rule-based classifier using joint angles + vertical velocity.

    Rules (all thresholds tunable via TUNE dict below):

      STANDING:
        - Left knee angle  > KNEE_STRAIGHT  (typically 155°)
        - Right knee angle > KNEE_STRAIGHT
        - Hip angle        > HIP_STRAIGHT   (typically 150°)

      SITTING:
        - Left knee angle  between KNEE_SIT_LO and KNEE_SIT_HI  (60°–120°)
        - Right knee angle between KNEE_SIT_LO and KNEE_SIT_HI
        - Hip angle        < HIP_SIT        (typically 130°)

      JUMPING:
        - Hip midpoint Y is rising fast (negative pixel delta in image coords)
          OR hip Y is clearly above the standing baseline by JUMP_THRESH pixels
        - Knees near-extended (both > KNEE_JUMP, typically 140°) at peak
    """

    # ── Tuning parameters ──────────────────
    TUNE = {
        "KNEE_STRAIGHT" : 155,   # deg — both knees for standing
        "KNEE_SIT_LO"   :  50,   # deg — min knee bend for sitting
        "KNEE_SIT_HI"   : 145,   # deg — max knee bend for sitting
        "HIP_STRAIGHT"  : 150,   # deg — hip angle for standing
        "HIP_SIT"       : 160,   # deg — relaxed; knee angle is the primary sitting signal
        "KNEE_JUMP"     : 140,   # deg — knees at jump peak
        "JUMP_VEL_THR"  :  -0.012, # normalised Y/frame — upward velocity threshold
        "JUMP_DISP_THR" :  0.06,  # normalised Y — displacement above baseline
        "SMOOTHING"     :   7,   # frames for smoothing window
        "BASELINE_FRAMES": 30,   # frames used to compute standing baseline
    }

    def __init__(self):
        self.history       = deque(maxlen=self.TUNE["SMOOTHING"])
        self.hip_y_hist    = deque(maxlen=10)   # recent normalised hip Y
        self.baseline_y    = None               # standing hip Y baseline
        self.baseline_buf  = deque(maxlen=self.TUNE["BASELINE_FRAMES"])

    # ------------------------------------------------------------------
    def classify(self, lms):
        """
        lms: list of 33 landmark objects (lm.x, lm.y, lm.z, lm.visibility)
        Returns: (activity_str, angles_dict, debug_dict)
        """
        t = self.TUNE

        # ── Visibility check ──────────────────────
        # Ankles excluded — they go off-screen when sitting.
        required = [HIP_L, HIP_R, KNEE_L, KNEE_R, SHOULDER_L, SHOULDER_R]
        if any(lms[i.value].visibility < 0.4 for i in required):
            return "UNKNOWN", {}, {}

        lm = lms  # shorthand

        # ── Compute knee angles ───────────────────
        # Use hip->knee->ankle when ankle is visible.
        # Fall back to thigh-vector angle when ankle is off-screen (sitting).
        def knee_angle(hip_idx, knee_idx, ankle_idx):
            if lm[ankle_idx.value].visibility >= 0.3:
                return angle(lm[hip_idx.value], lm[knee_idx.value], lm[ankle_idx.value])
            else:
                hip  = np.array([lm[hip_idx.value].x,  lm[hip_idx.value].y])
                knee = np.array([lm[knee_idx.value].x, lm[knee_idx.value].y])
                vec  = knee - hip
                vertical = np.array([0.0, 1.0])
                cos = np.dot(vec, vertical) / (np.linalg.norm(vec) + 1e-6)
                thigh_angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
                # thigh horizontal (~90 deg) = knee bent (~90 deg)
                # thigh vertical  (~0  deg) = knee straight (~170 deg)
                return max(50.0, 170.0 - thigh_angle * 0.9)

        knee_l = knee_angle(HIP_L, KNEE_L, ANKLE_L)
        knee_r = knee_angle(HIP_R, KNEE_R, ANKLE_R)
        hip_l  = angle(lm[SHOULDER_L.value], lm[HIP_L.value], lm[KNEE_L.value])
        hip_r  = angle(lm[SHOULDER_R.value], lm[HIP_R.value], lm[KNEE_R.value])

        knee_avg = (knee_l + knee_r) / 2
        hip_avg  = (hip_l  + hip_r)  / 2

        angles = {
            "L Knee": knee_l,
            "R Knee": knee_r,
            "L Hip" : hip_l,
            "R Hip" : hip_r,
        }

        # ── Hip midpoint Y (normalised 0-1, 0=top) ──
        hip_y = (lm[HIP_L.value].y + lm[HIP_R.value].y) / 2.0
        self.hip_y_hist.append(hip_y)

        # Hip vertical velocity (negative = moving up)
        hip_vel = 0.0
        if len(self.hip_y_hist) >= 2:
            hip_vel = self.hip_y_hist[-1] - self.hip_y_hist[-2]

        # ── Update standing baseline ──────────────
        # Accumulate when pose looks like standing
        if knee_avg > t["KNEE_STRAIGHT"] and hip_avg > t["HIP_STRAIGHT"]:
            self.baseline_buf.append(hip_y)
        if len(self.baseline_buf) >= 5:
            self.baseline_y = float(np.mean(self.baseline_buf))

        # Jump displacement above baseline
        jump_disp = 0.0
        if self.baseline_y is not None:
            jump_disp = self.baseline_y - hip_y   # positive = above baseline

        debug = {
            "knee_avg"  : knee_avg,
            "hip_avg"   : hip_avg,
            "hip_vel"   : hip_vel,
            "jump_disp" : jump_disp,
            "baseline_y": self.baseline_y,
        }

        # ── CLASSIFICATION RULES ──────────────────

        # --- JUMPING ---
        # Primary: hip moving upward faster than threshold
        # Secondary: body clearly above standing baseline
        jumping = (
            hip_vel < t["JUMP_VEL_THR"]
            or jump_disp > t["JUMP_DISP_THR"]
        )

        # --- STANDING ---
        standing = (
            knee_avg > t["KNEE_STRAIGHT"]
            and hip_avg  > t["HIP_STRAIGHT"]
        )

        # --- SITTING ---
        # Knee bend is the primary and most reliable sitting signal.
        # Hip angle not required — varies too much with posture and camera.
        sitting = (
            t["KNEE_SIT_LO"] < knee_avg < t["KNEE_SIT_HI"]
        )

        # Priority: JUMPING > STANDING > SITTING
        if jumping:
            raw = "JUMPING"
        elif standing:
            raw = "STANDING"
        elif sitting:
            raw = "SITTING"
        else:
            raw = "UNKNOWN"

        # ── Smoothing ─────────────────────────────
        self.history.append(raw)
        counts = {a: self.history.count(a) for a in ["STANDING","SITTING","JUMPING","UNKNOWN"]}
        smoothed = max(counts, key=counts.get)

        return smoothed, angles, debug

    def reset_baseline(self):
        self.baseline_y = None
        self.baseline_buf.clear()
        self.hip_y_hist.clear()


# ─────────────────────────────────────────
#  DRAWING HELPERS
# ─────────────────────────────────────────
def draw_angle_label(frame, landmark, angle_val, label, w, h):
    x, y = px(landmark, w, h)
    text = f"{label}: {angle_val:.0f}°"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x+4, y-th-6), (x+tw+12, y+4), (15,15,15), -1)
    cv2.putText(frame, text, (x+8, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0,255,200), 1, cv2.LINE_AA)


def draw_bounding_box(frame, lms, w, h):
    xs, ys = [], []
    for lm in lms:
        if lm.visibility > 0.3:
            xs.append(int(lm.x * w))
            ys.append(int(lm.y * h))
    if not xs:
        return
    x1 = max(0, min(xs)-25);  y1 = max(0, min(ys)-25)
    x2 = min(w-1, max(xs)+25); y2 = min(h-1, max(ys)+25)
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,60,60), 6)
    cv2.rectangle(frame, (x1,y1), (x2,y2), C_BOX, 2)


def draw_activity_banner(frame, activity, w, h):
    color = ACTIVITY_COLORS.get(activity, ACTIVITY_COLORS["UNKNOWN"])

    # Big bold activity text centred at top
    font   = cv2.FONT_HERSHEY_DUPLEX
    scale  = 1.6
    thick  = 3
    (tw, th), _ = cv2.getTextSize(activity, font, scale, thick)
    x = (w - tw) // 2
    y = 58

    # Pill background
    pad = 14
    cv2.rectangle(frame, (x-pad, y-th-pad), (x+tw+pad, y+pad),
                  (10, 10, 10), -1)
    cv2.rectangle(frame, (x-pad, y-th-pad), (x+tw+pad, y+pad),
                  color, 2)

    # Shadow + text
    cv2.putText(frame, activity, (x+2, y+2), font, scale, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(frame, activity, (x,   y),   font, scale, color,   thick,   cv2.LINE_AA)


def draw_debug_panel(frame, debug, w, h):
    lines = [
        f"Knee avg : {debug.get('knee_avg', 0):.1f} deg",
        f"Hip  avg : {debug.get('hip_avg',  0):.1f} deg",
        f"Hip  vel : {debug.get('hip_vel',  0):.4f}",
        f"Jump disp: {debug.get('jump_disp',0):.4f}",
    ]
    base_x, base_y = 14, h - 130
    cv2.rectangle(frame, (base_x-4, base_y-18),
                  (base_x+210, base_y + 22*len(lines)), (10,10,10), -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (base_x, base_y + i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (160, 200, 160), 1, cv2.LINE_AA)


def draw_angle_key(frame, angles, lms, w, h):
    """Draw angles at the actual joint positions on the skeleton."""
    lm = lms
    pairs = {
        "L Knee": lm[mp_pose.PoseLandmark.LEFT_KNEE.value],
        "R Knee": lm[mp_pose.PoseLandmark.RIGHT_KNEE.value],
        "L Hip" : lm[mp_pose.PoseLandmark.LEFT_HIP.value],
        "R Hip" : lm[mp_pose.PoseLandmark.RIGHT_HIP.value],
    }
    for label, landmark in pairs.items():
        if label in angles and landmark.visibility > 0.4:
            draw_angle_label(frame, landmark, angles[label], label, w, h)


# ─────────────────────────────────────────
#  LEGEND
# ─────────────────────────────────────────
def draw_legend(frame, w, h):
    items = [
        ("STANDING", ACTIVITY_COLORS["STANDING"],
         "knees >155 deg, hips >150 deg"),
        ("SITTING",  ACTIVITY_COLORS["SITTING"],
         "knees 60-120 deg, hips <130 deg"),
        ("JUMPING",  ACTIVITY_COLORS["JUMPING"],
         "upward hip velocity / rise above baseline"),
    ]
    bx, by = w - 370, 14
    box_h  = 14 + len(items)*30
    cv2.rectangle(frame, (bx-10, by-6), (w-10, by+box_h), (10,10,10), -1)
    cv2.rectangle(frame, (bx-10, by-6), (w-10, by+box_h),
                  (60,60,60), 1)
    cv2.putText(frame, "Detection rules", (bx, by+12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)
    for i, (label, color, rule) in enumerate(items):
        y = by + 30 + i*28
        cv2.rectangle(frame, (bx, y-12), (bx+12, y+2), color, -1)
        cv2.putText(frame, label, (bx+18, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
        cv2.putText(frame, rule, (bx+18, y+13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (140,140,140), 1, cv2.LINE_AA)


# ─────────────────────────────────────────
#  CONFIDENCE BAR  (how sure are we?)
# ─────────────────────────────────────────
def draw_confidence_bar(frame, history, w, h):
    acts = ["STANDING", "SITTING", "JUMPING"]
    bar_w = 160
    bar_x = 14
    bar_y = h - 55
    n     = max(len(history), 1)

    cv2.putText(frame, "Confidence", (bar_x, bar_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)

    for i, act in enumerate(acts):
        conf  = history.count(act) / n
        filled = int(conf * bar_w)
        color = ACTIVITY_COLORS[act]
        bx = bar_x
        by = bar_y + i * 16

        cv2.rectangle(frame, (bx, by), (bx+bar_w, by+10), (40,40,40), -1)
        if filled > 0:
            cv2.rectangle(frame, (bx, by), (bx+filled, by+10), color, -1)
        cv2.putText(frame, f"{act[:3]} {conf*100:.0f}%",
                    (bx+bar_w+8, by+9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


# ─────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    classifier     = ActivityClassifier()
    prev_time      = time.time()
    screenshot_idx = 0

    with mp_pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
        model_complexity=1,
        smooth_landmarks=True,
    ) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]

            # ── Inference ────────────────────────────
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = pose.process(rgb)
            rgb.flags.writeable = True

            # ── Slight dark overlay ───────────────────
            overlay = frame.copy()
            cv2.rectangle(overlay, (0,0), (w,h), (0,0,0), -1)
            frame = cv2.addWeighted(frame, 0.82, overlay, 0.18, 0)

            activity = "UNKNOWN"
            angles   = {}
            debug    = {}

            if result.pose_landmarks:
                lms = result.pose_landmarks.landmark

                # Draw skeleton
                mp_drawing.draw_landmarks(
                    frame,
                    result.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing.DrawingSpec(
                        color=C_JOINT, thickness=3, circle_radius=4),
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=C_BONE, thickness=2),
                )

                # Bounding box
                draw_bounding_box(frame, lms, w, h)

                # Classify
                activity, angles, debug = classifier.classify(lms)

                # Draw angles at joints
                draw_angle_key(frame, angles, lms, w, h)

                # Confidence bars
                draw_confidence_bar(frame, classifier.history, w, h)

            # ── HUD ──────────────────────────────────
            draw_activity_banner(frame, activity, w, h)
            draw_legend(frame, w, h)
            draw_debug_panel(frame, debug, w, h)

            # FPS
            now  = time.time()
            fps  = 1.0 / (now - prev_time + 1e-9)
            prev_time = now
            cv2.putText(frame, f"FPS {fps:.0f}", (14, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)

            cv2.putText(frame, "Q: quit  S: screenshot  R: reset baseline",
                        (14, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90,90,90), 1)

            cv2.imshow("Activity Tracker — Phase 2", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                fname = f"activity_{screenshot_idx:03d}.jpg"
                cv2.imwrite(fname, frame)
                print(f"Saved {fname}")
                screenshot_idx += 1
            elif key == ord('r'):
                classifier.reset_baseline()
                print("Jump baseline reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()