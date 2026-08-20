import cv2

# Initialize webcam
camera = cv2.VideoCapture(0)

# Check if camera is accessible
if not camera.isOpened():
    print("Error: Could not access the camera.")
    exit()

print("Camera opened successfully.")
print("Press 'q' to exit.")

while True:

    # Capture frame from camera
    ret, frame = camera.read()

    # Check if frame is captured
    if not ret:
        print("Error: Failed to capture frame.")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Invert grayscale image
    inverted = cv2.bitwise_not(gray)

    # Apply Gaussian blur
    blur = cv2.GaussianBlur(inverted, (21, 21), 0)

    # Invert blurred image
    inverted_blur = cv2.bitwise_not(blur)

    # Create pencil sketch
    sketch = cv2.divide(
        gray,
        inverted_blur,
        scale=256.0
    )

    # Display original camera
    cv2.imshow("Camera", frame)

    # Display sketch
    cv2.imshow("Pencil Sketch", sketch)

    # Press q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting...")
        break

# Release camera
camera.release()

# Close all windows
cv2.destroyAllWindows()