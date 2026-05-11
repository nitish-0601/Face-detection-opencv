import cv2

# Load the face detection model that comes with OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Open webcam - 0 means default camera
video_cap = cv2.VideoCapture(0)

if not video_cap.isOpened():
    print("Error: Could not open camera. Close Zoom/Teams first.")
else:
    print("Press 'a' in the video window to quit")
    
    while True:
        ret, frame = video_cap.read()
        if not ret:
            print("Can't read frame")
            break
        
        # Convert to grayscale - face detection works better
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces: scaleFactor=1.1, minNeighbors=5
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        
        # Draw blue rectangles around each face
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Show the video in a real window
        cv2.imshow("Face Detection - Press 'a' to quit", frame)
        
        # Quit if you press 'a'
        if cv2.waitKey(1) == ord('a'):
            break

    video_cap.release()
    cv2.destroyAllWindows()
    print("Camera closed")