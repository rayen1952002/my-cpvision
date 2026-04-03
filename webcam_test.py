import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
import numpy as np

print("=" * 50)
print("FACIAL EMOTION RECOGNITION - WEBCAM")
print("=" * 50)

# Load model
print("Loading model...")
model = load_model('best_model.keras')
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
print(f"Model loaded! Trained to recognize {len(emotion_labels)} emotions")

# Load face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Start webcam
print("\nStarting webcam... Press 'q' to quit")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot open webcam")
    print("Make sure your webcam is connected and not in use")
    exit()

print("Webcam ready! Look at the camera...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        # Extract face and prepare for model
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = face / 255.0
        face = face.reshape(1, 48, 48, 1)
        
        # Predict emotion
        pred = model.predict(face, verbose=0)
        emotion_idx = np.argmax(pred)
        emotion = emotion_labels[emotion_idx]
        confidence = np.max(pred)
        
        # Color based on emotion
        colors = {'Happy': (0, 255, 255), 'Sad': (255, 0, 0), 'Angry': (0, 0, 255),
                  'Surprise': (255, 255, 0), 'Fear': (255, 0, 255), 'Disgust': (0, 255, 0),
                  'Neutral': (200, 200, 200)}
        color = colors.get(emotion, (0, 255, 0))
        
        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{emotion} ({confidence:.1%})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    
    # Show instruction
    cv2.putText(frame, "Press 'q' to quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow('Facial Emotion Recognition - Real-time', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\nWebcam closed!")
