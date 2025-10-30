import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# Initialize mediapipe and screen settings
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
screen_width, screen_height = pyautogui.size()

# For smooth cursor movement
prev_x, prev_y = 0, 0
smooth_factor = 0.8  # higher = smoother, lower = faster

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not found! Please check your webcam connection.")
    exit()

print("✅ Air Mouse Started! Move your index finger to move the cursor.")
print("👉 Pinch Index + Thumb = Left Click | Pinch Middle + Thumb = Right Click | Press 'q' to quit.")

def smooth_move(x, y):
    """Smooth cursor movement."""
    global prev_x, prev_y
    prev_x = prev_x + (x - prev_x) * (1 - smooth_factor)
    prev_y = prev_y + (y - prev_y) * (1 - smooth_factor)
    pyautogui.moveTo(prev_x, prev_y)

def distance(p1, p2):
    """Calculate Euclidean distance between two Mediapipe landmarks."""
    return np.hypot(p2.x - p1.x, p2.y - p1.y)

# Start detection
with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # mirror image for natural movement
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_frame)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                # Draw hand landmarks
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Get key fingertips
                index_tip = hand_landmarks.landmark[8]
                thumb_tip = hand_landmarks.landmark[4]
                middle_tip = hand_landmarks.landmark[12]

                # Map coordinates to screen
                x = int((1 - index_tip.x) * screen_width)
                y = int(index_tip.y * screen_height)

                # Move cursor
                smooth_move(x, y)

                # Visual feedback
                cv2.circle(frame, (int(index_tip.x * frame.shape[1]), int(index_tip.y * frame.shape[0])), 10, (0, 255, 0), -1)

                # Measure distances for clicks
                dist_thumb_index = distance(thumb_tip, index_tip)
                dist_thumb_middle = distance(thumb_tip, middle_tip)

                # Left click (thumb + index)
                if dist_thumb_index < 0.03:
                    pyautogui.click()
                    cv2.putText(frame, 'Left Click', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    time.sleep(0.25)

                # Right click (thumb + middle)
                elif dist_thumb_middle < 0.03:
                    pyautogui.rightClick()
                    cv2.putText(frame, 'Right Click', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                    time.sleep(0.3)

        # Show video feed
        cv2.imshow("Air Mouse", frame)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("🛑 Air Mouse stopped.")
