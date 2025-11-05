import cv2
import mediapipe as mp
import pyautogui
import webbrowser
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# all buttons positions on the screen camera (x1, y1, x2, y2)
buttons = {
    "YouTube": (50, 50, 250, 150),
    "WhatsApp": (300, 50, 500, 150),
    "Instagram": (550, 50, 750, 150),
    "Settings": (800, 50, 1000, 150),
    "Google": (1050, 50, 1250, 150)
}

clicked = {name: False for name in buttons}

cap = cv2.VideoCapture(0)
scroll_position = 0

while True:
    success, img = cap.read()
    if not success:
        break

    h, w, c = img.shape
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    # Draw buttons
    for i, (name, (x1, y1, x2, y2)) in enumerate(buttons.items()):
        color = (0, 255, 0) if not clicked[name] else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        cv2.putText(img, name, (x1 + 20, y1 + 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            for id, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)

                # Index finger tip
                if id == 8:
                    cv2.circle(img, (cx, cy), 15, (255, 0, 0), cv2.FILLED)

                    # Scroll control area
                    if cy > 400:
                        pyautogui.scroll(-30)  # Scroll down
                    elif cy < 200:
                        pyautogui.scroll(30)   # Scroll up

                    # Button click detection
                    for name, (x1, y1, x2, y2) in buttons.items():
                        if x1 < cx < x2 and y1 < cy < y2:
                            if not clicked[name]:
                                if name == "YouTube":
                                    webbrowser.open("https://www.youtube.com")
                                elif name == "WhatsApp":
                                    webbrowser.open("https://web.whatsapp.com")
                                elif name == "Instagram":
                                    webbrowser.open("https://www.instagram.com")
                                elif name == "Settings":
                                    pyautogui.hotkey("win", "i")  # Windows settings
                                elif name == "Google":
                                    webbrowser.open("https://www.google.com")
                                clicked[name] = True
                                time.sleep(1)
                        else:
                            clicked[name] = False

    cv2.imshow("AI Hand Gesture Control", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()