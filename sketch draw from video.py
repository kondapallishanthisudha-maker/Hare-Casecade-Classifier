import cv2

# Set video path
video_path = r"D:\Practicals\Hare Casecade Classifier\video.mp4"

# Open video
cap = cv2.VideoCapture(video_path)

# Check if video opened
if not cap.isOpened():
    print("Error: Could not open video!")
    exit()

print("Video opened successfully. Starting sketch effect...")

while True:

    # Read frame
    ret, frame = cap.read()

    # Check if video ended
    if not ret:
        print("Video ended.")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Invert grayscale image
    inverted = cv2.bitwise_not(gray)

    # Apply Gaussian blur
    blur = cv2.GaussianBlur(inverted, (21, 21), 0)

    # Invert blurred image
    inverted_blur = cv2.bitwise_not(blur)

    # Create sketch
    sketch = cv2.divide(
        gray,
        inverted_blur,
        scale=256.0
    )

    # Display sketch
    cv2.imshow("Video Sketch", sketch)

    # Press q to exit
    if cv2.waitKey(30) & 0xFF == ord('q'):
        print("Exiting...")
        break

# Release video
cap.release()

# Close windows
cv2.destroyAllWindows()