import cv2
import mediapipe as mp
import numpy as np

# === Khởi tạo MediaPipe ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.7,
    max_num_hands=2
)
mp_draw = mp.solutions.drawing_utils
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# === Load ảnh hiển thị cử chỉ ===
WINDOW_WIDTH, WINDOW_HEIGHT = 1280, 720
def load_and_resize(path):
    img = cv2.imread(path)
    return cv2.resize(img, (WINDOW_WIDTH, WINDOW_HEIGHT)) if img is not None else None

img_finger_mouth = load_and_resize('image_finger_mouth.jpg')
img_pointing = load_and_resize('image_pointing.jpg')
img_thumb_up = load_and_resize('image_thumb_up.jpg')
img_two_hands = load_and_resize('image_two_hands.jpg')
img_shh = load_and_resize('image_shh.jpg')

# === Webcam setup ===
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_HEIGHT)

# === Biến điều khiển ===
gesture_history = []
HISTORY_SIZE = 8
last_stable_gesture = None
gesture_hold_frames = 0
MIN_HOLD_FRAMES = 10


# === CÁC HÀM XỬ LÝ ===
def is_finger_in_mouth(hand_landmarks, mouth_center_x, mouth_center_y):
    """Ngón trỏ ở vùng miệng lệch trái hoặc phải"""
    if mouth_center_x is None or mouth_center_y is None:
        return False
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    dx = abs(index_tip.x - mouth_center_x)
    dy = abs(index_tip.y - mouth_center_y)
    in_mouth_zone = dy < 0.08 and 0.05 < dx < 0.15
    return in_mouth_zone

def is_pointing_gesture(hand_landmarks):
    """Ngón trỏ duỗi, các ngón khác co"""
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    middle_pip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    ring_pip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    pinky_pip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP]

    index_extended = index_tip.y < index_pip.y
    middle_curled = middle_tip.y > middle_pip.y - 0.05
    ring_curled = ring_tip.y > ring_pip.y - 0.05
    pinky_curled = pinky_tip.y > pinky_pip.y - 0.05

    return index_extended and middle_curled and ring_curled and pinky_curled

def is_thumb_up(hand_landmarks):
    """Ngón cái giơ lên"""
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    thumb_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_MCP]
    wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
    thumb_up = thumb_tip.y < wrist.y
    thumb_extended = thumb_tip.y < thumb_ip.y < thumb_mcp.y

    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    middle_pip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    ring_pip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    pinky_pip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP]
    others_curled = (
        index_tip.y > index_pip.y and
        middle_tip.y > middle_pip.y and
        ring_tip.y > ring_pip.y and
        pinky_tip.y > pinky_pip.y
    )
    return thumb_up and thumb_extended and others_curled

def is_two_hands(results):
    return results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2

def is_shh_gesture(hand_landmarks, mouth_center_x, mouth_center_y):
    """Ngón trỏ đặt thẳng ở giữa miệng"""
    if mouth_center_x is None or mouth_center_y is None:
        return False
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    dx = abs(index_tip.x - mouth_center_x)
    dy = abs(index_tip.y - mouth_center_y)
    near_center = dx < 0.05 and dy < 0.1
    vertical_index = abs(index_tip.x - index_pip.x) < abs(index_tip.y - index_pip.y) * 0.5
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    middle_pip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    ring_pip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    pinky_pip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP]
    others_curled = middle_tip.y > middle_pip.y and ring_tip.y > ring_pip.y and pinky_tip.y > pinky_pip.y
    return near_center and vertical_index and others_curled

# def draw_detection_zone(frame):
#     height, width = frame.shape[:2]
#     x1, x2 = int(0.35 * width), int(0.65 * width)
#     y1, y2 = int(0.15 * height), int(0.5 * height)
#     section_width = (x2 - x1) // 3
#     overlay = frame.copy()
#     cv2.rectangle(overlay, (x1, y1), (x1 + section_width, y2), (255, 100, 0), -1)
#     cv2.rectangle(overlay, (x1 + section_width, y1), (x1 + 2 * section_width, y2), (0, 255, 255), -1)
#     cv2.rectangle(overlay, (x1 + 2 * section_width, y1), (x2, y2), (255, 100, 0), -1)
#     cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
#     cv2.putText(frame, "Left/Right: finger", (x1, y1 - 40),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
#     cv2.putText(frame, "Center: shh", (x1 + section_width, y1 - 10),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

def smooth_gesture(gesture):
    global last_stable_gesture, gesture_hold_frames
    gesture_history.append(gesture)
    if len(gesture_history) > HISTORY_SIZE:
        gesture_history.pop(0)
    gesture_count = gesture_history.count(gesture)
    threshold = HISTORY_SIZE * 0.6
    if gesture is not None and gesture_count > threshold:
        gesture_hold_frames += 1
        if gesture_hold_frames >= MIN_HOLD_FRAMES:
            last_stable_gesture = gesture
    else:
        gesture_hold_frames = max(0, gesture_hold_frames - 1)
        if gesture is None and gesture_hold_frames == 0:
            none_count = gesture_history.count(None)
            if none_count > HISTORY_SIZE * 0.7:
                last_stable_gesture = None
    return last_stable_gesture

# === In hướng dẫn ===
print("=" * 60)
print("MediaPipe Gesture Recognition - Dual Display")
print("=" * 60)
print("- Try putting your finger in the center for 'shh'")
print("- Move slightly left/right for 'finger to mouth'")
print("- Point, thumbs up, or use two hands!")
print("- Press 'q' to quit")
print("=" * 60)

gesture_display = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
cv2.putText(gesture_display, 'Waiting for gesture...', (350, 380),
           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

cv2.namedWindow("Camera Feed", cv2.WINDOW_NORMAL)
cv2.namedWindow("Detected Gesture", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Camera Feed", 640, 480)
cv2.resizeWindow("Detected Gesture", 640, 480)
cv2.moveWindow("Camera Feed", 0, 0)
cv2.moveWindow("Detected Gesture", 650, 0)

# === Main Loop ===
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    face_results = face_mesh.process(rgb_frame)
    mouth_center_x, mouth_center_y = None, None
    camera_display = frame.copy()
    detected_gesture = None

    if face_results.multi_face_landmarks:
        for face_landmarks in face_results.multi_face_landmarks:
            left_mouth = face_landmarks.landmark[61]
            right_mouth = face_landmarks.landmark[291]
            mouth_center_x = (left_mouth.x + right_mouth.x) / 2
            mouth_center_y = (left_mouth.y + right_mouth.y) / 2
            h, w = frame.shape[:2]
            cv2.circle(camera_display, (int(mouth_center_x * w), int(mouth_center_y * h)), 5, (0, 0, 255), -1)

    # draw_detection_zone(camera_display)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(camera_display, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            if is_shh_gesture(hand_landmarks, mouth_center_x, mouth_center_y):
                detected_gesture = "shh"
            elif is_finger_in_mouth(hand_landmarks, mouth_center_x, mouth_center_y):
                detected_gesture = "finger_in_mouth"
            elif is_pointing_gesture(hand_landmarks):
                detected_gesture = "pointing"
            elif is_thumb_up(hand_landmarks):
                detected_gesture = "thumb_up"

    if is_two_hands(results):
        detected_gesture = "two_hands"

    smooth_detected = smooth_gesture(detected_gesture)

    if smooth_detected == "finger_in_mouth" and img_finger_mouth is not None:
        gesture_display = img_finger_mouth.copy()
    elif smooth_detected == "pointing" and img_pointing is not None:
        gesture_display = img_pointing.copy()
    elif smooth_detected == "thumb_up" and img_thumb_up is not None:
        gesture_display = img_thumb_up.copy()
    elif smooth_detected == "two_hands" and img_two_hands is not None:
        gesture_display = img_two_hands.copy()
    elif smooth_detected == "shh" and img_shh is not None:
        gesture_display = img_shh.copy()
    else:
        gesture_display = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
        cv2.putText(gesture_display, 'No gesture detected', (350, 340),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

    cv2.putText(camera_display, "Press 'q' to quit", (20, WINDOW_HEIGHT - 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow('Camera Feed', camera_display)
    cv2.imshow('Detected Gesture', gesture_display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
