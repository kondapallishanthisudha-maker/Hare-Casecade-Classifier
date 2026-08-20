import cv2

# Load the image
image = cv2.imread(
    r"D:\Practicals\Hare Casecade Classifier\image.jpg"
)

# Check if image is loaded
if image is None:
    print("Error: Image not found!")
    exit()

# Convert image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Invert the grayscale image
inverted = cv2.bitwise_not(gray)

# Apply Gaussian Blur
blur = cv2.GaussianBlur(inverted, (21, 21), 0)

# Invert the blurred image
inverted_blur = cv2.bitwise_not(blur)

# Create pencil sketch
sketch = cv2.divide(gray, inverted_blur, scale=256.0)

# Display original image
cv2.imshow("Original Image", image)

# Display sketch
cv2.imshow("Sketch", sketch)

# Wait for key
cv2.waitKey(0)

# Close windows
cv2.destroyAllWindows()