import cv2
import streamlit as st
import mediapipe as mp
import numpy as np

st.set_page_config(page_title="Hand Gesture Recognition", layout="wide")

# Initialize mediapipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Function to detect hand gestures
def detect_gesture(landmarks):
    """Basic gesture detection using finger positions"""
    finger_tips = [4, 8, 12, 16, 20]
    finger_fold_status = []

    # Thumb
    if landmarks[finger_tips[0]].x < landmarks[finger_tips[0] - 1].x:
        finger_fold_status.append(1)
    else:
        finger_fold_status.append(0)

    # Other 4 fingers
    for tip in finger_tips[1:]:
        if landmarks[tip].y < landmarks[tip - 2].y:
            finger_fold_status.append(1)  # finger open
        else:
            finger_fold_status.append(0)  # finger closed

    # Map gestures
    if finger_fold_status == [0,1,0,0,0]:
        return "Thumbs Up 👍"
    elif finger_fold_status == [1,0,0,0,0]:
        return "Thumbs Down 👎"
    elif finger_fold_status == [0,1,1,0,0]:
        return "Peace ✌️"
    elif finger_fold_status == [0,1,1,1,1]:
        return "Open Palm ✋"
    elif finger_fold_status == [0,0,0,0,0]:
        return "Fist ✊"
    else:
        return "Unknown"

# Streamlit app
st.title("✋ Hand Gesture Recognition")
st.write("Show your hand to the camera and perform gestures (👍 👎 ✌️ ✋ ✊).")

run = st.checkbox("Start Camera")

FRAME_WINDOW = st.image([])

if run:
    cap = cv2.VideoCapture(0)
    with mp_hands.Hands(min_detection_confidence=0.7,
                        min_tracking_confidence=0.7,
                        max_num_hands=1) as hands:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.write("Failed to access camera")
                break

            # Flip & convert BGR to RGB
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb_frame)

            gesture_text = "No Hand"

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    gesture_text = detect_gesture(hand_landmarks.landmark)

            # Display detected gesture
            cv2.putText(frame, gesture_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2, cv2.LINE_AA)

            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()
