import cv2

#load the pre trained haar cascade classifier for the face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# start video capture from the default webcam(0)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error COuld not open camera")
    exit()

while True:
    #capture frame by frame
    ret, frame = cap.read()

    #if frame is read correctly , ret will be True
    if not ret:
        print("Error: failed to capture image")
        break

# Convert frame to grayscale (face detection wokrs better on grayscale)
    gray = cv2.cvtColor(frame, cv2.COLOR.BGR2RGB)

# detect faces to the grayscale image
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1,minNeigbors=5,minSize=(30,30))

#draw rectanles around the faces
    for (x,y,w,h) in faces:
        cv2.rectangle(frame, (x,y), (x + w, y + h), (255, 0, 0), 2) #blue rectanle with thickness

    #display the resulting face
    cv2.imshow('face Detection - Press q to quit', frame)

#break the loop when the 'q' key is pressed 
    if cv2.waitkey(1) & 0xff == ord('q'):
        break

# release the capture and lose any open windows
cap.release()
cv2.destroyAllWindos()