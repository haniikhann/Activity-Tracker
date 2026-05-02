"""
=============================================================
  BODY TRACKER - PHASE 2
  Activity: SITTING / STANDING / WALKING / JOGGING / RUNNING
  Detection method: skeleton movement SPEED (landmark velocity)
  Uses: MediaPipe Pose + OpenCV
=============================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# ─────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc  = a - b, c - b
    cosine  = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return round(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))), 1)

def get_landmark(landmarks, idx, w, h):
    lm = landmarks[idx]
    return int(lm.x * w), int(lm.y * h)

def get_bounding_box(landmarks, w, h, padding=20):
    xs, ys = [], []
    for lm in landmarks:
        if lm.visibility > 0.3:
            xs.append(int(lm.x * w))
            ys.append(int(lm.y * h))
    if not xs:
        return None
    return (max(0, min(xs)-padding), max(0, min(ys)-padding),
            min(w-1, max(xs)+padding), min(h-1, max(ys)+padding))

def draw_angle(frame, point, angle, label=""):
    x, y = point
    text  = f"{label}{angle}°" if label else f"{angle}°"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x-4, y-th-6), (x+tw+4, y+4), (20,20,20), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0,255,200), 1, cv2.LINE_AA)

# ─────────────────────────────────────────
#  COLORS
# ─────────────────────────────────────────
JOINT_COLOR = (0, 255, 180)
BONE_COLOR  = (255, 255, 255)
BOX_COLOR   = (0, 220, 255)

ACTIVITY_STYLE = {
    "SITTING"  : ("SITTING",   (255, 180,  60)),
    "STANDING" : ("STANDING",  (  0, 255, 120)),
    "WALKING"  : ("WALKING",   (  0, 200, 255)),
    "JOGGING"  : ("JOGGING",   ( 60, 140, 255)),
    "RUNNING"  : ("RUNNING",   (  0,  60, 255)),
}

ANGLE_JOINTS = {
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


# ─────────────────────────────────────────────────────────────────────────────
#  ACTIVITY DETECTOR  — velocity-based
#
#  Core idea (matches your description exactly):
#    Standing  → skeleton barely moves           → speed ≈ 0
#    Walking   → skeleton moves slowly           → low speed
#    Jogging   → skeleton moves a little faster  → medium speed
#    Running   → skeleton moves very fast        → high speed
#    Sitting   → hip angle collapses             → detected first
#
#  HOW SPEED IS MEASURED
#  ─────────────────────
#  Every frame we track 4 key landmarks (both hips + both ankles).
#  Speed = average per-frame displacement (normalised coords, 0-1 scale)
#  of those 4 points, smoothed over a rolling window.
#  This is robust because:
#    • It uses normalised coords → works regardless of how close/far you are
#    • No zero-crossing counters → no fake step events from noise
#    • Hips move even when walking in place (body bob)
#    • Ankles add extra signal when legs swing
#
#  THRESHOLDS (tunable)
#  ────────────────────
#    speed < THRESH_STILL   → STANDING   (barely any motion)
#    speed < THRESH_WALK    → WALKING    (slow skeleton movement)
#    speed < THRESH_JOG     → JOGGING    (moderate movement)
#    speed >= THRESH_JOG    → RUNNING    (fast movement)
# ─────────────────────────────────────────────────────────────────────────────
class ActivityDetector:

    # ── Tune these 4 values if classification feels off ───────────────
    THRESH_STILL = 0.0015   # below → STANDING
    THRESH_WALK  = 0.0055   # below → WALKING
    THRESH_JOG   = 0.0120   # below → JOGGING, above → RUNNING

    SIT_HIP_THRESH = 120.0  # hip angle below this → SITTING

    WINDOW      = 12    # frames to smooth speed over (~0.4 s at 30 fps)
    HOLD_FRAMES = 15    # frames a new state must persist before switching
    # ──────────────────────────────────────────────────────────────────

    # Landmark indices we track for velocity
    _TRACK_IDS = [
        mp_pose.PoseLandmark.LEFT_HIP.value,
        mp_pose.PoseLandmark.RIGHT_HIP.value,
        mp_pose.PoseLandmark.LEFT_ANKLE.value,
        mp_pose.PoseLandmark.RIGHT_ANKLE.value,
    ]

    def __init__(self):
        # previous (x, y) per tracked landmark  {idx: (x, y)}
        self._prev_pos   = {}
        # rolling buffer of per-frame mean speeds
        self._speed_buf  = deque(maxlen=self.WINDOW)
        self._state      = "STANDING"
        self._hold_count = 0
        self._hold_cand  = "STANDING"

    def update(self, lms, angles: dict) -> str:
        # ── 1. Sitting check (geometry, not motion) ──────────────────
        avg_hip = (angles.get("L Hip", 180.0) + angles.get("R Hip", 180.0)) / 2.0
        if avg_hip < self.SIT_HIP_THRESH:
            return self._commit("SITTING")

        # ── 2. Compute per-frame speed across tracked landmarks ───────
        frame_speeds = []
        for idx in self._TRACK_IDS:
            lm = lms[idx]
            if lm.visibility < 0.4:
                continue
            cur = (lm.x, lm.y)
            if idx in self._prev_pos:
                px, py = self._prev_pos[idx]
                dist = np.hypot(cur[0] - px, cur[1] - py)
                frame_speeds.append(dist)
            self._prev_pos[idx] = cur

        if frame_speeds:
            self._speed_buf.append(float(np.mean(frame_speeds)))

        # ── 3. Not enough data yet → keep current state ───────────────
        if len(self._speed_buf) < self.WINDOW // 2:
            return self._state

        # ── 4. Smoothed speed (mean over window) ─────────────────────
        speed = float(np.mean(self._speed_buf))

        # ── 5. Classify by speed band ─────────────────────────────────
        if speed < self.THRESH_STILL:
            raw = "STANDING"
        elif speed < self.THRESH_WALK:
            raw = "WALKING"
        elif speed < self.THRESH_JOG:
            raw = "JOGGING"
        else:
            raw = "RUNNING"

        return self._commit(raw)

    def _commit(self, raw: str) -> str:
        """Hysteresis: only switch state after HOLD_FRAMES of agreement."""
        if raw == self._state:
            self._hold_count = 0
            self._hold_cand  = raw
        else:
            if raw == self._hold_cand:
                self._hold_count += 1
            else:
                self._hold_cand  = raw
                self._hold_count = 1
            if self._hold_count >= self.HOLD_FRAMES:
                self._state      = raw
                self._hold_count = 0
        return self._state

    def debug_info(self) -> str:
        speed = float(np.mean(self._speed_buf)) if self._speed_buf else 0.0
        return (f"speed:{speed:.4f}  "
                f"[still<{self.THRESH_STILL}"
                f" walk<{self.THRESH_WALK}"
                f" jog<{self.THRESH_JOG}]"
                f"  hold:{self._hold_count}/{self.HOLD_FRAMES}")


# ─────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time        = time.time()
    screenshot_count = 0
    detector         = ActivityDetector()

    with mp_pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
        model_complexity=1,
        smooth_landmarks=True,
    ) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("❌  Cannot read from webcam.")
                break

            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = pose.process(rgb)
            rgb.flags.writeable = True

            overlay = frame.copy()
            cv2.rectangle(overlay, (0,0),(w,h),(0,0,0),-1)
            frame = cv2.addWeighted(frame, 0.85, overlay, 0.15, 0)

            activity = "STANDING"

            if result.pose_landmarks:
                lms = result.pose_landmarks.landmark

                # Skeleton
                mp_drawing.draw_landmarks(
                    frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing.DrawingSpec(
                        color=JOINT_COLOR, thickness=3, circle_radius=4),
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=BONE_COLOR, thickness=2),
                )

                # Bounding box
                box = get_bounding_box(lms, w, h, padding=25)
                if box:
                    x1,y1,x2,y2 = box
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,80,80),6)
                    cv2.rectangle(frame,(x1,y1),(x2,y2),BOX_COLOR,2)
                    cv2.putText(frame,"PERSON",(x1+6,y1-8),
                                cv2.FONT_HERSHEY_SIMPLEX,0.6,BOX_COLOR,2,cv2.LINE_AA)

                # Joint angles
                frame_angles = {}
                for label,(a_idx,b_idx,c_idx) in ANGLE_JOINTS.items():
                    a = get_landmark(lms, a_idx.value, w, h)
                    b = get_landmark(lms, b_idx.value, w, h)
                    c = get_landmark(lms, c_idx.value, w, h)
                    if min(lms[a_idx.value].visibility,
                           lms[b_idx.value].visibility,
                           lms[c_idx.value].visibility) > 0.4:
                        ang = calculate_angle(a, b, c)
                        frame_angles[label] = ang
                        draw_angle(frame, b, ang, label+": ")

                # Activity detection
                activity = detector.update(lms, frame_angles)

                # Debug bar
                cv2.putText(frame, detector.debug_info(), (14, h-36),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            (100,100,100), 1, cv2.LINE_AA)

            # ── Activity banner (top-right) ───────────────────────────
            label_text, label_color = ACTIVITY_STYLE.get(
                activity, ("UNKNOWN", (200,200,200)))

            (sw, sh), _ = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
            bx1,by1 = w-sw-34, 14
            bx2,by2 = w-10,    sh+28
            cv2.rectangle(frame,(bx1,by1),(bx2,by2),(20,20,20),-1)
            cv2.rectangle(frame,(bx1,by1),(bx2,by2),label_color,2)
            cv2.putText(frame,label_text,(bx1+8,by2-8),
                        cv2.FONT_HERSHEY_SIMPLEX,1.1,label_color,3,cv2.LINE_AA)

            # FPS
            now = time.time()
            fps = 1.0/(now-prev_time+1e-9)
            prev_time = now
            cv2.putText(frame,f"FPS:{fps:.1f}",(14,30),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(200,200,200),2,cv2.LINE_AA)

            status = "✓ BODY DETECTED" if result.pose_landmarks else "⚠ NO BODY FOUND"
            color  = (0,255,120)        if result.pose_landmarks else (0,80,255)
            cv2.putText(frame,status,(14,60),
                        cv2.FONT_HERSHEY_SIMPLEX,0.65,color,2,cv2.LINE_AA)

            cv2.putText(frame,"Q:Quit  S:Screenshot",(14,h-14),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(120,120,120),1)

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