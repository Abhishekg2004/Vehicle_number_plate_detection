import cv2
import easyocr

# Initialize EasyOCR Reader
reader = easyocr.Reader(['en'])

# Path to your test image
image_path = 'C:/Users/abhir/yolov8/examples_images_videos/1.png'  # 👈 replace with your image filename

# Read image
image = cv2.imread(image_path)

if image is None:
    print("❌ Error: Image not found. Please check the path.")
    exit()

# Run OCR on the image
results = reader.readtext(image)

# Display results in console
print("\n🔍 Detected Text:")
for (bbox, text, prob) in results:
    print(f"Text: {text} | Confidence: {prob:.2f}")

    # Draw bounding box and text on image
    (top_left, top_right, bottom_right, bottom_left) = bbox
    top_left = tuple(map(int, top_left))
    bottom_right = tuple(map(int, bottom_right))
    cv2.rectangle(image, top_left, bottom_right, (0, 255, 0), 2)
    cv2.putText(image, text, (top_left[0], top_left[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

# Show image with detected text
cv2.imshow("OCR Result", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

