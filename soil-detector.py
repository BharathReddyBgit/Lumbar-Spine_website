import cv2
import numpy as np
import os

# --- Configuration ---
# Define the path to your input image.
# Replace 'path/to/your/image.jpg' with the actual path to an image file
# that you want to analyze for soil.
# Example: 'soil_sample.jpg' or 'C:/Users/YourUser/Desktop/image.png'
IMAGE_PATH = 'D:/soil.jpg' # Changed the path here!

# Define the lower and upper bounds for soil color in HSV color space.
# These values are approximate for common brown/earthy soil tones.
# You might need to adjust these values based on the specific type of soil
# and lighting conditions in your images.
# Hue (0-179), Saturation (0-255), Value (0-255)
# Lower bound for brown/earthy tones
LOWER_SOIL_COLOR = np.array([10, 50, 50])
# Upper bound for brown/earthy tones
UPPER_SOIL_COLOR = np.array([30, 255, 255])

# --- Soil Naming Function (Highly Simplistic) ---
def get_soil_name_from_color(avg_hsv_color):
    """
    Attempts to assign a very basic 'soil name' based on average HSV color.
    WARNING: This is a highly simplistic and NOT scientifically accurate method
             for true soil classification (e.g., clay, sand, loam).
             True soil classification requires more advanced techniques
             (e.g., texture analysis, lab tests, machine learning models).

    Args:
        avg_hsv_color (tuple): A tuple (H, S, V) representing the average color
                               of the detected soil region.

    Returns:
        str: A descriptive name for the soil color, or "Unknown Soil Type" if not detected.
    """
    if avg_hsv_color is None:
        return "No Soil Detected"

    h, s, v = avg_hsv_color

    # These ranges are arbitrary and for demonstration only.
    # Hue: 0-179, Saturation: 0-255, Value: 0-255

    # Reddish/Orange-brown soil
    if (h >= 0 and h <= 15) and (s >= 50 and s <= 255) and (v >= 50 and v <= 255):
        return "Reddish Brown Soil"
    # Light Brown/Yellowish soil
    elif (h >= 15 and h <= 40) and (s >= 30 and s <= 150) and (v >= 100 and v <= 255):
        return "Light Brown Soil"
    # Dark Brown/Blackish soil (low hue, higher saturation, lower value)
    elif (h >= 0 and h <= 25) and (s >= 50 and s <= 255) and (v >= 20 and v <= 100):
        return "Dark Brown Soil"
    # Greyish soil (low saturation, varying value)
    elif (s >= 0 and s <= 50) and (v >= 50 and v <= 200):
        return "Greyish Soil"
    else:
        return "Unclassified Soil Color"


# --- Main Detection Logic ---
def detect_soil(image_path):
    """
    Detects soil regions in an image using color-based segmentation and
    attempts to assign a very basic soil name based on color.

    Args:
        image_path (str): The path to the input image file.

    Returns:
        tuple: A tuple containing:
            - original_image (numpy.ndarray): The original image.
            - masked_image (numpy.ndarray): The image with only detected soil regions.
            - soil_mask (numpy.ndarray): The binary mask indicating soil regions.
            - soil_name (str): The very basic, color-based soil name.
            - None: If the image cannot be loaded.
    """
    if not os.path.exists(image_path):
        print(f"Error: Image not found at '{image_path}'. Please check the path.")
        return None, None, None, "Error: Image Not Found"

    # 1. Load the image
    print(f"Loading image from: {image_path}")
    original_image = cv2.imread(image_path)

    if original_image is None:
        print(f"Error: Could not load image from '{image_path}'. Check if it's a valid image file.")
        return None, None, None, "Error: Could Not Load Image"

    # Resize image for consistent processing and display (optional, but good for large images)
    # You can adjust the width as needed. Height will be scaled proportionally.
    # If you don't want to resize, comment out the following two lines.
    scale_percent = 50 # percent of original size
    width = int(original_image.shape[1] * scale_percent / 100)
    height = int(original_image.shape[0] * scale_percent / 100)
    dim = (width, height)
    original_image = cv2.resize(original_image, dim, interpolation = cv2.INTER_AREA)

    # 2. Convert the image from BGR to HSV color space
    # HSV (Hue, Saturation, Value) is often better for color segmentation
    # than RGB because it separates color information (Hue) from intensity (Value).
    hsv_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2HSV)

    # 3. Create a binary mask based on the defined color range
    # The inRange function checks if each pixel's HSV values fall within the
    # specified lower and upper bounds. Pixels within the range become white (255),
    # and pixels outside become black (0).
    soil_mask = cv2.inRange(hsv_image, LOWER_SOIL_COLOR, UPPER_SOIL_COLOR)

    # 4. Apply morphological operations to refine the mask (optional, but recommended)
    # These operations help to remove noise and fill small gaps in the mask.
    # 'erode' shrinks white regions, 'dilate' expands them.
    # A 'kernel' defines the shape and size of the neighborhood for the operation.
    kernel = np.ones((5, 5), np.uint8) # 5x5 square kernel

    # Erosion followed by Dilation (Opening): Removes small objects and noise.
    soil_mask = cv2.morphologyEx(soil_mask, cv2.MORPH_OPEN, kernel)
    # Dilation followed by Erosion (Closing): Fills small holes and connects nearby objects.
    soil_mask = cv2.morphologyEx(soil_mask, cv2.MORPH_CLOSE, kernel)

    # 5. Apply the mask to the original image
    # This operation keeps only the pixels from the original image where the mask is white (255).
    # All other pixels (where the mask is black) are set to black in the output image.
    masked_image = cv2.bitwise_and(original_image, original_image, mask=soil_mask)

    # 6. Calculate the average color of the detected soil area for naming
    average_soil_color_hsv = None
    # Find the non-zero pixels (i.e., detected soil pixels) in the mask
    non_zero_pixels = np.where(soil_mask == 255)
    if non_zero_pixels[0].size > 0: # Check if any soil was detected
        # Get the HSV values for the detected soil pixels
        h_values = hsv_image[:, :, 0][non_zero_pixels]
        s_values = hsv_image[:, :, 1][non_zero_pixels]
        v_values = hsv_image[:, :, 2][non_zero_pixels]

        avg_h = np.mean(h_values)
        avg_s = np.mean(s_values)
        avg_v = np.mean(v_values)
        average_soil_color_hsv = (avg_h, avg_s, avg_v)

    # Get the basic soil name based on the average color
    soil_name = get_soil_name_from_color(average_soil_color_hsv)

    return original_image, masked_image, soil_mask, soil_name

# --- Execution ---
if __name__ == "__main__":
    # Perform soil detection
    original_img, detected_soil_img, soil_mask_img, soil_name_result = detect_soil(IMAGE_PATH)

    if original_img is not None:
        # Display the results
        # cv2.imshow() creates a window to display the image.
        # cv2.waitKey(0) waits indefinitely until a key is pressed.
        # cv2.destroyAllWindows() closes all OpenCV windows.

        # Display the original image
        cv2.imshow("Original Image", original_img)

        # Display the detected soil regions
        cv2.imshow("Detected Soil", detected_soil_img)

        # Display the binary mask of soil
        cv2.imshow("Soil Mask", soil_mask_img)

        # Print the detected soil name to the console
        print(f"\nDetected Soil Name (Color-Based, Simplistic): {soil_name_result}")

        print("\nDisplaying images. Press any key to close windows...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print(f"Soil detection could not be performed due to an error: {soil_name_result}")

