# New_fixed_dlib_fullscreen.py
# Same logic as your fixed dlib script but the camera display opens fullscreen
# - press 'f' to toggle fullscreen on/off
# - press 'q' or 'Esc' to quit (clean release)
# - fits frames to screen while preserving aspect ratio

from scipy.spatial import distance
from imutils import face_utils
import imutils
import dlib
import cv2
from pygame import mixer
import numpy as np
import time
import os
import sys

# ---------------- audio init (safe) ----------------
audio_available = True
try:
    mixer.init()
except Exception as e:
    print("Warning: pygame mixer init failed:", e)
    audio_available = False

def play_sound(path):
    if not audio_available:
        print("[AUDIO] would play:", path)
        return
    try:
        if os.path.exists(path):
            mixer.music.load(path)
            mixer.music.play()
        else:
            print("[AUDIO] file not found:", path)
    except Exception as e:
        print("Warning playing audio:", e)

# ---------------- helper functions ----------------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    if C == 0:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear

def mouth_aspect_ratio(mouth):
    if mouth.shape[0] < 6:
        return 0.0
    upper_idxs = [2, 3, 4]
    lower_idxs = [8, 9, 10]
    left_corner = 0
    right_corner = 6
    N = mouth.shape[0]
    upper_idxs = [i for i in upper_idxs if i < N]
    lower_idxs = [i for i in lower_idxs if i < N]
    left_corner = left_corner if left_corner < N else 0
    right_corner = right_corner if right_corner < N else N - 1
    top_mean = np.mean(mouth[upper_idxs], axis=0)
    bottom_mean = np.mean(mouth[lower_idxs], axis=0)
    vertical = distance.euclidean(top_mean, bottom_mean)
    width = distance.euclidean(mouth[left_corner], mouth[right_corner])
    if width == 0:
        return 0.0
    mar = vertical / width
    return mar

def eye_distance(left_eye, right_eye):
    left_eye_center = np.mean(left_eye, axis=0)
    right_eye_center = np.mean(right_eye, axis=0)
    return np.abs(left_eye_center[0] - right_eye_center[0])

# ---------------- thresholds & params ----------------
thresh_eye = 0.25
thresh_mouth = 0.35
frame_check_eye = 20
frame_check_mouth = 40
frame_check_direction = 45

# ---------------- dlib model setup ----------------
predictor_path = "shape_predictor_68_face_landmarks.dat"
if not os.path.exists(predictor_path):
    print("ERROR: shape predictor file not found:", predictor_path)
    print("Download it and place it in the script folder: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
    sys.exit(1)

detect = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor(predictor_path)

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["mouth"]

# ---------------- camera open with fallback ----------------
def open_camera(preferred_index=0):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:
        try:
            cap = cv2.VideoCapture(preferred_index, backend)
            if cap.isOpened():
                print(f"Opened camera index {preferred_index} with backend {backend}")
                return cap
            cap.release()
        except Exception:
            pass
    for idx in range(1, 4):
        for backend in backends:
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    print(f"Opened camera index {idx} with backend {backend}")
                    return cap
                cap.release()
            except Exception:
                pass
    return None

cap = open_camera(0)
if cap is None or not cap.isOpened():
    print("ERROR: could not open camera. Try closing other apps, check Camera app, permissions, or change device index.")
    sys.exit(1)

# ---------------- display setup: fullscreen window ----------------
win_name = "Drive Aware Alarm - Fullscreen"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
# initially set to fullscreen
cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
is_fullscreen = True

# function to get native screen size (cross-platform attempt)
def get_screen_size():
    try:
        # tkinter approach (works generally)
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w = root.winfo_screenwidth()
        h = root.winfo_screenheight()
        root.destroy()
        return int(w), int(h)
    except Exception:
        # fallback
        return 1920, 1080

screen_w, screen_h = get_screen_size()

# ---------------- main loop ----------------
flag_eye = 0
flag_mouth = 0
flag_direction = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.05)
            ret, frame = cap.read()
            if not ret or frame is None:
                print("ERROR: couldn't grab frame from camera. Exiting.")
                break

        # Resize frame to fit screen while preserving aspect ratio
        # get frame size
        fh, fw = frame.shape[:2]
        # compute scaling factor
        scale = min(screen_w / fw, screen_h / fh)
        new_w = int(fw * scale)
        new_h = int(fh * scale)
        frame_resized = cv2.resize(frame, (new_w, new_h))

        # center the frame on a black canvas the size of the screen so aspect ratio letterboxing is centered
        canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
        x_offset = (screen_w - new_w) // 2
        y_offset = (screen_h - new_h) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = frame_resized
        frame = canvas

        # process detection on a copy scaled down for speed (optional)
        proc_frame = imutils.resize(frame, width=1000)  # keep detection reasonable size if needed
        gray = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=40)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Because detection expects the same coordinates as drawn on frame, compute mapping scale
        scale_x = frame.shape[1] / proc_frame.shape[1]
        scale_y = frame.shape[0] / proc_frame.shape[0]

        subjects = detect(gray, 0)
        for subject in subjects:
            shape = predict(gray, subject)
            shape = face_utils.shape_to_np(shape)

            # rescale shape points to fullscreen canvas coordinates
            shape[:, 0] = (shape[:, 0] * scale_x).astype(int)
            shape[:, 1] = (shape[:, 1] * scale_y).astype(int)

            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            mouth = shape[mStart:mEnd]

            leftEAR = eye_aspect_ratio(leftEye)
            rightEAR = eye_aspect_ratio(rightEye)
            ear = (leftEAR + rightEAR) / 2.0

            mouth_mar = mouth_aspect_ratio(mouth)
            leftEyeHull = cv2.convexHull(leftEye)
            rightEyeHull = cv2.convexHull(rightEye)
            mouthHull = cv2.convexHull(mouth)

            cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 2)
            cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 2)
            cv2.drawContours(frame, [mouthHull], -1, (255, 0, 0), 2)

            gaze_direction = eye_distance(leftEye, rightEye)

            # eye / drowsiness
            if ear > thresh_eye:
                flag_eye = 0
                cv2.putText(frame, "AWAKE", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 255, 0), 3)
            else:
                flag_eye += 1
                if flag_eye >= frame_check_eye:
                    cv2.putText(frame, "DROWSINESS DETECTED!!!", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 255), 3)
                    play_sound("music.wav")

            # mouth / yawning
            if mouth_mar < thresh_mouth:
                cv2.putText(frame, "ACTIVE", (screen_w - 300, screen_h - 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                flag_mouth = 0
            else:
                flag_mouth += 1
                if flag_mouth >= frame_check_mouth:
                    cv2.putText(frame, "YAWNS DETECTED!!!", (screen_w - 600, screen_h - 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                    play_sound("music.wav")
                    flag_mouth = 0

            # gaze / direction
            if gaze_direction < (frame.shape[1] * 0.20):
                flag_direction += 1
                if flag_direction > frame_check_direction:
                    flag_direction = 0
                    cv2.putText(frame, "FOCUS ON THE DRIVING", (screen_w//2 - 300, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 255), 3)
                    play_sound("focus.wav")
            else:
                flag_direction = 0

            # debug overlay
            cv2.putText(frame, f"EAR:{ear:.3f}", (screen_w - 260, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, f"MAR:{mouth_mar:.3f}", (screen_w - 260, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        # show fullscreen frame
        cv2.imshow(win_name, frame)

        key = cv2.waitKey(1) & 0xFF
        # quit keys
        if key == ord("q") or key == 27:
            break
        # toggle fullscreen
        if key == ord("f"):
            is_fullscreen = not is_fullscreen
            if is_fullscreen:
                cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

finally:
    try:
        if audio_available:
            mixer.music.stop()
    except Exception:
        pass
    try:
        cap.release()
    except Exception:
        pass
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    print("Cleanup done. Exiting.")
