import cv2

face_cascade = cv2.CascadeClassifier("face_default.xml")
eye_cascade = cv2.CascadeClassifier("eye_ref.xml")
smile_cascade = cv2.CascadeClassifier("smile_ref.xml")

camera = cv2.VideoCapture(0)

img_merem = cv2.imread("merem.png")
img_nyengir = cv2.imread("nyengir.png")
img_senyum = cv2.imread("senyum.png")
img_neutral = cv2.imread("neutral.png")

def show_output_image(frame, image):
    if image is None:
        return frame
    
    image = cv2.resize(image, (150, 150))
    frame[10:160, 10:160] = image
    return frame

while True:
    ret, frame = camera.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    output_image = img_neutral 
    for (x, y, w, h) in faces:

        roi_gray = gray[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10)
        smiles = smile_cascade.detectMultiScale(roi_gray, 1.7, 20)

        # Mata Nutup
        if len(eyes) == 0:
            output_image = img_merem

        # Senyum / Nyengir
        for (sx, sy, sw, sh) in smiles:
            smile_ratio = sw / w

            if smile_ratio > 0.3:
                output_image = img_nyengir
            else:
                output_image = img_senyum
            break

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

    frame = show_output_image(frame, output_image)

    cv2.imshow("Expression Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()