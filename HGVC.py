import cv2
import mediapipe as mp
import numpy as np
import math
from pycaw.pycaw import AudioUtilities

# 1. Initialize Webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # Width
cap.set(4, 480)  # Height

# 2. Initialize MediaPipe Hand Tracking
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# 3. Initialize Pycaw Audio Control (Updated for newer pycaw)
devices = AudioUtilities.GetSpeakers()
volume = devices.EndpointVolume

vol_range = volume.GetVolumeRange()
min_vol = vol_range[0]  # Typically -65.25 dB
max_vol = vol_range[1]  # Typically 0.0 dB

vol_bar = 400
vol_per = 0

while True:
    success, img = cap.read()
    if not success:
        break

    # Flip image horizontally for a mirror-view experience
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    lm_list = []
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, _ = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy])
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    if lm_list:
        # Landmark 4: Thumb tip | Landmark 8: Index finger tip
        x1, y1 = lm_list[4][1], lm_list[4][2]
        x2, y2 = lm_list[8][1], lm_list[8][2]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        # Draw circles on tips and a line connecting them
        cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
        cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)

        # Calculate Euclidean distance between thumb and index finger
        length = math.hypot(x2 - x1, y2 - y1)

        # Map hand distance (30px to 220px) to system volume range
        vol = np.interp(length, [30, 220], [min_vol, max_vol])
        vol_bar = np.interp(length, [30, 220], [400, 150])
        vol_per = np.interp(length, [30, 220], [0, 100])

        volume.SetMasterVolumeLevel(vol, None)

        # Visual feedback when fingers are pinched close together (mute threshold)
        if length < 30:
            cv2.circle(img, (cx, cy), 10, (0, 255, 0), cv2.FILLED)

    # Draw Volume Bar UI
    cv2.rectangle(img, (50, 150), (85, 400), (255, 0, 0), 3)
    cv2.rectangle(img, (50, int(vol_bar)), (85, 400), (255, 0, 0), cv2.FILLED)
    cv2.putText(img, f'{int(vol_per)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Hand Gesture Volume Controller", img)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()