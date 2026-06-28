import cv2
import numpy as np

# Load face detection model
face_proto = "models/opencv_face_detector.pbtxt"
face_model = "models/opencv_face_detector_uint8.pb"
face_net = cv2.dnn.readNet(face_model, face_proto)

# Load gender detection model
gender_proto = "models/gender_deploy.prototxt"
gender_model = "models/gender_net.caffemodel"
gender_net = cv2.dnn.readNet(gender_model, gender_proto)

# Load eye detection (built into OpenCV, no download needed)
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
GENDER_LIST = ["Male", "Female"]

def detect_faces(net, frame, conf_threshold=0.5):
    frame_height = frame.shape[0]
    frame_width = frame.shape[1]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], True, False)
    net.setInput(blob)
    detections = net.forward()
    face_boxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frame_width)
            y1 = int(detections[0, 0, i, 4] * frame_height)
            x2 = int(detections[0, 0, i, 5] * frame_width)
            y2 = int(detections[0, 0, i, 6] * frame_height)
            face_boxes.append([x1, y1, x2, y2])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return frame, face_boxes

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Starting Face, Eye & Gender Detection. Press 'q' or 'Esc' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame, face_boxes = detect_faces(face_net, frame)

    for (x1, y1, x2, y2) in face_boxes:
        # Extract face region with padding
        padding = 20
        face = frame[max(0, y1 - padding):min(y2 + padding, frame.shape[0] - 1),
                      max(0, x1 - padding):min(x2 + padding, frame.shape[1] - 1)]

        if face.shape[0] == 0 or face.shape[1] == 0:
            continue

        # Gender prediction
        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
        gender_net.setInput(blob)
        gender_preds = gender_net.forward()
        gender = GENDER_LIST[gender_preds[0].argmax()]

        # Eye detection within the face region
        gray_face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        eyes = eye_cascade.detectMultiScale(gray_face)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(frame, (x1 - padding + ex, y1 - padding + ey),
                          (x1 - padding + ex + ew, y1 - padding + ey + eh), (255, 0, 0), 2)

        # Label with gender
        label = f"{gender}"
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Face, Eye & Gender Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # 27 = Esc key, backup quit option
        break

cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)  # forces window cleanup on Windows