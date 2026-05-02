


"""
=============================================================
  BODY TRACKER - PHASE 3
  Activity + Gesture / Violence Detection
  ─────────────────────────────────────────
  NON-VIOLENCE : hand wave, handshake
  VIOLENCE     : choke  →  RED ALERT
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

# ──────────────────────────────────────────────────────────────────────────────
#  HELPERS  (unchanged from before)
# ──────────────────────────────────────────────────────────────────────────────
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

def vis(lms, idx, thresh=0.4):
    """Quick visibility check for a landmark index."""
    return lms[idx].visibility > thresh

def lm_xy(lms, idx):
    """Return normalised (x, y) for a landmark."""
    return lms[idx].x, lms[idx].y

# ──────────────────────────────────────────────────────────────────────────────
#  COLORS / STYLES
# ──────────────────────────────────────────────────────────────────────────────
JOINT_COLOR = (0, 255, 180)
BONE_COLOR  = (255, 255, 255)
BOX_COLOR   = (0, 220, 255)

ACTIVITY_STYLE = {
    "SITTING"  : ("SITTING",  (255, 180,  60)),
    "STANDING" : ("STANDING", (  0, 255, 120)),
    "WALKING"  : ("WALKING",  (  0, 200, 255)),
    "JOGGING"  : ("JOGGING",  ( 60, 140, 255)),
    "RUNNING"  : ("RUNNING",  (  0,  60, 255)),
}

# Gesture label → (display text, BGR color, is_violent)
GESTURE_STYLE = {
    "NONE"      : ("",               (200, 200, 200), False),
    "WAVE"      : ("HAND WAVE",      ( 80, 220,  80), False),
    "HANDSHAKE" : ("HANDSHAKE",      ( 80, 200, 100), False),
    "HUG"       : ("HUGGING",        (100, 180, 255), False),
    "PUNCH"     : ("PUNCH DETECTED", (  0,  30, 220), True),
    "CHOKE"     : ("CHOKE DETECTED", (  0,   0, 200), True),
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

# ──────────────────────────────────────────────────────────────────────────────
#  ACTIVITY DETECTOR  (velocity-based, unchanged)
# ──────────────────────────────────────────────────────────────────────────────
class ActivityDetector:
    THRESH_STILL = 0.0015
    THRESH_WALK  = 0.0055
    THRESH_JOG   = 0.0120
    SIT_HIP_THRESH = 120.0
    WINDOW      = 12
    HOLD_FRAMES = 15

    _TRACK_IDS = [
        mp_pose.PoseLandmark.LEFT_HIP.value,
        mp_pose.PoseLandmark.RIGHT_HIP.value,
        mp_pose.PoseLandmark.LEFT_ANKLE.value,
        mp_pose.PoseLandmark.RIGHT_ANKLE.value,
    ]

    def __init__(self):
        self._prev_pos   = {}
        self._speed_buf  = deque(maxlen=self.WINDOW)
        self._state      = "STANDING"
        self._hold_count = 0
        self._hold_cand  = "STANDING"

    def update(self, lms, angles):
        avg_hip = (angles.get("L Hip", 180.0) + angles.get("R Hip", 180.0)) / 2.0
        if avg_hip < self.SIT_HIP_THRESH:
            return self._commit("SITTING")

        frame_speeds = []
        for idx in self._TRACK_IDS:
            lm = lms[idx]
            if lm.visibility < 0.4:
                continue
            cur = (lm.x, lm.y)
            if idx in self._prev_pos:
                px, py = self._prev_pos[idx]
                frame_speeds.append(np.hypot(cur[0]-px, cur[1]-py))
            self._prev_pos[idx] = cur

        if frame_speeds:
            self._speed_buf.append(float(np.mean(frame_speeds)))

        if len(self._speed_buf) < self.WINDOW // 2:
            return self._state

        speed = float(np.mean(self._speed_buf))
        if   speed < self.THRESH_STILL: raw = "STANDING"
        elif speed < self.THRESH_WALK:  raw = "WALKING"
        elif speed < self.THRESH_JOG:   raw = "JOGGING"
        else:                           raw = "RUNNING"
        return self._commit(raw)

    def _commit(self, raw):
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


# ──────────────────────────────────────────────────────────────────────────────
#  GESTURE / VIOLENCE DETECTOR
#
#  Each gesture is a pure geometric rule evaluated every frame.
#  A confidence counter (deque of recent True/False votes) smooths
#  each rule — gesture fires only if enough recent frames agree.
#
#  GESTURE RULES
#  ─────────────
#  WAVE      Wrist is raised above shoulder AND elbow angle > 70°
#            AND wrist shows fast lateral (X) oscillation
#
#  HANDSHAKE Both wrists are at roughly the same height (|Δy| < 0.08)
#            AND both are in front of body (x between shoulders)
#            AND wrist-to-wrist distance < 0.18 (normalised)
#
#  HUG       Both wrists cross the body midline toward the opposite
#            shoulder — left wrist x > body_cx, right wrist x < body_cx
#            AND elbows are bent (elbow angle < 110°)
#
#  PUNCH     One wrist shoots forward (rapid X velocity spike) while
#            the elbow is nearly straight (angle > 145°) AND the wrist
#            ends up close to the opposite side's face/shoulder region
#
#  CHOKE     Both wrists are very close to the neck zone
#            (near centre-top of bounding box) simultaneously,
#            with elbows bent — sustained for > CHOKE_MIN_FRAMES
# ──────────────────────────────────────────────────────────────────────────────
class GestureDetector:

    # ── Smoothing window (frames) per gesture ─────────────────────────
    WAVE_WIN      = 12
    SHAKE_WIN     = 14
    HUG_WIN       = 16
    PUNCH_WIN     =  6   # short — punches are fast
    CHOKE_WIN     = 20   # longer — must be sustained

    # ── Thresholds ────────────────────────────────────────────────────
    WAVE_OSC_THRESH   = 0.030  # min wrist X peak-to-peak to count as waving
    WAVE_ABOVE_THRESH = 0.04   # wrist must be this far ABOVE shoulder (Δy)
    SHAKE_DIST_MAX    = 0.22   # max wrist-to-wrist distance for handshake
    SHAKE_DY_MAX      = 0.10   # max vertical difference between wrists
    HUG_ELBOW_MAX     = 115.0  # elbow angle below this = bent (hugging)
    PUNCH_ELBOW_MIN   = 140.0  # elbow nearly straight = arm extended
    PUNCH_VEL_MIN     = 0.025  # min wrist X velocity (normalised/frame)
    CHOKE_NECK_DIST   = 0.22   # both wrists within this of neck centre
    CHOKE_MIN_FRAMES  = 12     # must hold for this many frames

    # Landmark shortcuts
    L_SHOULDER = mp_pose.PoseLandmark.LEFT_SHOULDER.value
    R_SHOULDER = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
    L_ELBOW    = mp_pose.PoseLandmark.LEFT_ELBOW.value
    R_ELBOW    = mp_pose.PoseLandmark.RIGHT_ELBOW.value
    L_WRIST    = mp_pose.PoseLandmark.LEFT_WRIST.value
    R_WRIST    = mp_pose.PoseLandmark.RIGHT_WRIST.value
    L_EAR      = mp_pose.PoseLandmark.LEFT_EAR.value
    R_EAR      = mp_pose.PoseLandmark.RIGHT_EAR.value
    NOSE       = mp_pose.PoseLandmark.NOSE.value

    def __init__(self):
        # Smoothing vote buffers
        self._wave_buf  = deque(maxlen=self.WAVE_WIN)
        self._shake_buf = deque(maxlen=self.SHAKE_WIN)
        self._hug_buf   = deque(maxlen=self.HUG_WIN)
        self._punch_buf = deque(maxlen=self.PUNCH_WIN)
        self._choke_buf = deque(maxlen=self.CHOKE_WIN)

        # Wrist position history for oscillation / velocity
        self._lw_x_hist = deque(maxlen=16)  # left  wrist X
        self._rw_x_hist = deque(maxlen=16)  # right wrist X
        self._lw_prev   = None
        self._rw_prev   = None

        # Output
        self._gesture    = "NONE"
        self._hold_count = 0
        self._hold_cand  = "NONE"
        self.HOLD_FRAMES = 8

    # ── helpers ──────────────────────────────────────────────────────
    def _vote_rate(self, buf):
        """Fraction of True votes in a buffer (0.0 – 1.0)."""
        if not buf:
            return 0.0
        return sum(buf) / len(buf)

    def _wrist_osc(self, hist):
        """Peak-to-peak range of wrist X history."""
        if len(hist) < 4:
            return 0.0
        return max(hist) - min(hist)

    def _dist(self, ax, ay, bx, by):
        return np.hypot(ax - bx, ay - by)

    # ── main update ───────────────────────────────────────────────────
    def update(self, lms, angles: dict) -> str:
        """
        Returns gesture label: NONE / WAVE / HANDSHAKE / HUG / PUNCH / CHOKE
        Violence gestures take priority over non-violence.
        """
        # Require key landmarks to be visible
        needed = [self.L_SHOULDER, self.R_SHOULDER,
                  self.L_ELBOW,    self.R_ELBOW,
                  self.L_WRIST,    self.R_WRIST]
        if not all(lms[i].visibility > 0.35 for i in needed):
            self._push_all(False)
            return self._commit("NONE")

        # ── Unpack positions (normalised 0-1) ─────────────────────────
        lsx, lsy = lm_xy(lms, self.L_SHOULDER)
        rsx, rsy = lm_xy(lms, self.R_SHOULDER)
        lex, ley = lm_xy(lms, self.L_ELBOW)
        rex, rey = lm_xy(lms, self.R_ELBOW)
        lwx, lwy = lm_xy(lms, self.L_WRIST)
        rwx, rwy = lm_xy(lms, self.R_WRIST)

        body_cx  = (lsx + rsx) / 2.0   # horizontal body centre
        body_cy  = (lsy + rsy) / 2.0   # vertical shoulder midpoint

        # Neck centre ≈ midpoint of shoulders shifted up a little
        neck_x   = body_cx
        neck_y   = (lsy + rsy) / 2.0 - 0.06

        # Wrist velocity (current frame)
        lw_vel_x = abs(lwx - self._lw_prev[0]) if self._lw_prev else 0.0
        rw_vel_x = abs(rwx - self._rw_prev[0]) if self._rw_prev else 0.0

        # Update wrist histories
        self._lw_x_hist.append(lwx)
        self._rw_x_hist.append(rwx)
        self._lw_prev = (lwx, lwy)
        self._rw_prev = (rwx, rwy)

        # Elbow angles from already-computed dict (fallback to geometry)
        l_elbow_ang = angles.get("L Elbow", 180.0)
        r_elbow_ang = angles.get("R Elbow", 180.0)

        # ────────────────────────────────────────────────────────────────
        #  CHOKE  (highest priority — both wrists near neck)
        # ────────────────────────────────────────────────────────────────
        lw_neck_dist = self._dist(lwx, lwy, neck_x, neck_y)
        rw_neck_dist = self._dist(rwx, rwy, neck_x, neck_y)
        choke_raw = (lw_neck_dist < self.CHOKE_NECK_DIST and
                     rw_neck_dist < self.CHOKE_NECK_DIST and
                     l_elbow_ang  < 135.0 and
                     r_elbow_ang  < 135.0)
        self._choke_buf.append(choke_raw)

        # ────────────────────────────────────────────────────────────────
        #  PUNCH  (one arm extended rapidly toward opposite shoulder/face)
        # ────────────────────────────────────────────────────────────────
        # Left punch: left wrist extends toward right side
        l_punch = (l_elbow_ang > self.PUNCH_ELBOW_MIN and
                   lw_vel_x    > self.PUNCH_VEL_MIN   and
                   lwx         > body_cx)              # crossed midline
        # Right punch: right wrist extends toward left side
        r_punch = (r_elbow_ang > self.PUNCH_ELBOW_MIN and
                   rw_vel_x    > self.PUNCH_VEL_MIN   and
                   rwx         < body_cx)              # crossed midline
        self._punch_buf.append(l_punch or r_punch)

        # ────────────────────────────────────────────────────────────────
        #  HUG  (both arms wrap across body, elbows bent)
        # ────────────────────────────────────────────────────────────────
        # In a hug, left wrist goes to right side and vice versa
        hug_arms = (lwx > body_cx + 0.05 and   # L wrist on right side
                    rwx < body_cx - 0.05)       # R wrist on left side
        hug_bent = (l_elbow_ang < self.HUG_ELBOW_MAX and
                    r_elbow_ang < self.HUG_ELBOW_MAX)
        self._hug_buf.append(hug_arms and hug_bent)

        # ────────────────────────────────────────────────────────────────
        #  HANDSHAKE  (wrists close together at similar height in front)
        # ────────────────────────────────────────────────────────────────
        wrist_dist = self._dist(lwx, lwy, rwx, rwy)
        wrist_dy   = abs(lwy - rwy)
        # Both wrists roughly between the shoulders (not behind back)
        in_front   = (min(lsx, rsx) - 0.10 < lwx < max(lsx, rsx) + 0.10 and
                      min(lsx, rsx) - 0.10 < rwx < max(lsx, rsx) + 0.10)
        self._shake_buf.append(wrist_dist < self.SHAKE_DIST_MAX and
                               wrist_dy   < self.SHAKE_DY_MAX   and
                               in_front)

        # ────────────────────────────────────────────────────────────────
        #  WAVE  (one wrist raised above shoulder with lateral oscillation)
        # ────────────────────────────────────────────────────────────────
        l_raised = (lsy - lwy) > self.WAVE_ABOVE_THRESH   # Y inverted in image
        r_raised = (rsy - rwy) > self.WAVE_ABOVE_THRESH
        l_osc    = self._wrist_osc(self._lw_x_hist)
        r_osc    = self._wrist_osc(self._rw_x_hist)
        l_wave   = l_raised and l_osc > self.WAVE_OSC_THRESH and l_elbow_ang > 60
        r_wave   = r_raised and r_osc > self.WAVE_OSC_THRESH and r_elbow_ang > 60
        self._wave_buf.append(l_wave or r_wave)

        # ────────────────────────────────────────────────────────────────
        #  CLASSIFY  — violence beats non-violence
        # ────────────────────────────────────────────────────────────────
        choke_conf = self._vote_rate(self._choke_buf)
        punch_conf = self._vote_rate(self._punch_buf)
        hug_conf   = self._vote_rate(self._hug_buf)
        shake_conf = self._vote_rate(self._shake_buf)
        wave_conf  = self._vote_rate(self._wave_buf)

        # Thresholds for each gesture (tune these)
        if   choke_conf > 0.55: raw = "CHOKE"
        elif punch_conf > 0.50: raw = "PUNCH"
        elif hug_conf   > 0.55: raw = "HUG"
        elif shake_conf > 0.60: raw = "HANDSHAKE"
        elif wave_conf  > 0.55: raw = "WAVE"
        else:                   raw = "NONE"

        return self._commit(raw)

    def _push_all(self, val):
        """Push a value to all buffers (used when landmarks not visible)."""
        for buf in (self._wave_buf, self._shake_buf, self._hug_buf,
                    self._punch_buf, self._choke_buf):
            buf.append(val)

    def _commit(self, raw):
        """Hysteresis to prevent rapid flickering."""
        if raw == self._gesture:
            self._hold_count = 0
            self._hold_cand  = raw
        else:
            if raw == self._hold_cand:
                self._hold_count += 1
            else:
                self._hold_cand  = raw
                self._hold_count = 1
            if self._hold_count >= self.HOLD_FRAMES:
                self._gesture    = raw
                self._hold_count = 0
        return self._gesture

    def confidences(self):
        """Returns dict of raw confidence values for debug bar."""
        return {
            "wave" : self._vote_rate(self._wave_buf),
            "shake": self._vote_rate(self._shake_buf),
            "hug"  : self._vote_rate(self._hug_buf),
            "punch": self._vote_rate(self._punch_buf),
            "choke": self._vote_rate(self._choke_buf),
        }


# ──────────────────────────────────────────────────────────────────────────────
#  ALERT OVERLAY  — flashing red border for violence
# ──────────────────────────────────────────────────────────────────────────────
class AlertOverlay:
    def __init__(self):
        self._active     = False
        self._flash_time = 0.0
        self._alpha      = 0.0

    def trigger(self):
        self._active     = True
        self._flash_time = time.time()

    def clear(self):
        self._active = False

    def draw(self, frame):
        if not self._active:
            self._alpha = max(0.0, self._alpha - 0.08)
        else:
            # Pulse: oscillate alpha using sine
            t = time.time() - self._flash_time
            self._alpha = 0.35 + 0.25 * abs(np.sin(t * 4.0))

        if self._alpha < 0.01:
            return frame

        h, w = frame.shape[:2]
        border = 16
        overlay = frame.copy()

        # Red border bars
        cv2.rectangle(overlay, (0, 0),        (w, border),     (0, 0, 220), -1)
        cv2.rectangle(overlay, (0, h-border), (w, h),          (0, 0, 220), -1)
        cv2.rectangle(overlay, (0, 0),        (border, h),     (0, 0, 220), -1)
        cv2.rectangle(overlay, (w-border, 0), (w, h),          (0, 0, 220), -1)

        frame = cv2.addWeighted(frame, 1 - self._alpha,
                                overlay, self._alpha, 0)

        if self._active:
            # "VIOLENCE ALERT" text centred at top
            label = "!! VIOLENCE ALERT !!"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)
            tx = (w - tw) // 2
            ty = 50
            # Dark backing
            cv2.rectangle(frame, (tx-10, ty-th-8), (tx+tw+10, ty+8),
                          (10, 10, 10), -1)
            cv2.putText(frame, label, (tx, ty),
                        cv2.FONT_HERSHEY_DUPLEX, 1.1,
                        (30, 30, 255), 2, cv2.LINE_AA)

        return frame


# ──────────────────────────────────────────────────────────────────────────────
#  DRAW GESTURE BANNER
# ──────────────────────────────────────────────────────────────────────────────
def draw_gesture_banner(frame, gesture):
    label_text, label_color, _ = GESTURE_STYLE.get(
        gesture, ("", (200,200,200), False))
    if not label_text:
        return

    h, w = frame.shape[:2]
    (sw, sh), _ = cv2.getTextSize(
        label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    bx1 = w - sw - 34
    by1 = 80
    bx2 = w - 10
    by2 = by1 + sh + 18

    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (10,10,10), -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), label_color, 2)
    cv2.putText(frame, label_text, (bx1+8, by2-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, label_color, 2, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
#  DRAW CONFIDENCE DEBUG BAR
# ──────────────────────────────────────────────────────────────────────────────
def draw_conf_bar(frame, confs):
    h, w = frame.shape[:2]
    labels  = ["wave", "shake", "hug", "punch", "choke"]
    colors  = [(80,220,80),(80,200,100),(100,180,255),(0,100,220),(0,0,200)]
    bar_w   = 60
    spacing = 70
    start_x = 14
    bar_y   = h - 70
    bar_h   = 18

    for i, (key, col) in enumerate(zip(labels, colors)):
        x    = start_x + i * spacing
        conf = confs.get(key, 0.0)
        fill = int(bar_w * conf)

        cv2.rectangle(frame, (x, bar_y),
                      (x + bar_w, bar_y + bar_h),
                      (40,40,40), -1)
        if fill > 0:
            cv2.rectangle(frame, (x, bar_y),
                          (x + fill, bar_y + bar_h),
                          col, -1)
        cv2.rectangle(frame, (x, bar_y),
                      (x + bar_w, bar_y + bar_h),
                      (80,80,80), 1)
        cv2.putText(frame, key, (x, bar_y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    (150,150,150), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{conf:.2f}", (x, bar_y + bar_h + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                    (120,120,120), 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time        = time.time()
    screenshot_count = 0

    activity_det = ActivityDetector()
    gesture_det  = GestureDetector()
    alert        = AlertOverlay()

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

            # Dark vignette
            overlay = frame.copy()
            cv2.rectangle(overlay, (0,0),(w,h),(0,0,0),-1)
            frame = cv2.addWeighted(frame, 0.85, overlay, 0.15, 0)

            activity = "STANDING"
            gesture  = "NONE"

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

                # Activity & gesture
                activity = activity_det.update(lms, frame_angles)
                gesture  = gesture_det.update(lms, frame_angles)

                # Confidence debug bars
                draw_conf_bar(frame, gesture_det.confidences())

            # ── Violence alert overlay ─────────────────────────────────
            _, _, is_violent = GESTURE_STYLE.get(gesture, ("","",False))
            if is_violent:
                alert.trigger()
            else:
                alert.clear()

            frame = alert.draw(frame)

            # ── Activity banner (top-right) ───────────────────────────
            act_text, act_color = ACTIVITY_STYLE.get(
                activity, ("UNKNOWN", (200,200,200)))
            (sw, sh), _ = cv2.getTextSize(
                act_text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
            bx1,by1 = w-sw-34, 14
            bx2,by2 = w-10,    sh+28
            cv2.rectangle(frame,(bx1,by1),(bx2,by2),(20,20,20),-1)
            cv2.rectangle(frame,(bx1,by1),(bx2,by2),act_color,2)
            cv2.putText(frame,act_text,(bx1+8,by2-8),
                        cv2.FONT_HERSHEY_SIMPLEX,1.1,act_color,3,cv2.LINE_AA)

            # ── Gesture banner (below activity) ──────────────────────
            draw_gesture_banner(frame, gesture)

            # FPS
            now = time.time()
            fps = 1.0/(now-prev_time+1e-9)
            prev_time = now
            cv2.putText(frame,f"FPS:{fps:.1f}",(14,30),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(200,200,200),2,cv2.LINE_AA)

            status = "✓ BODY DETECTED" if result.pose_landmarks else "⚠ NO BODY FOUND"
            sc     = (0,255,120) if result.pose_landmarks else (0,80,255)
            cv2.putText(frame,status,(14,60),
                        cv2.FONT_HERSHEY_SIMPLEX,0.65,sc,2,cv2.LINE_AA)

            cv2.putText(frame,"Q:Quit  S:Screenshot",(14,h-14),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(120,120,120),1)

            cv2.imshow("Body Tracker v2", frame)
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