import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ==========================================
# 1. Configuration
# ==========================================
IMAGE_FOLDER = "images"
OUTPUT_FOLDER = "outputs"
CHART_FOLDER = os.path.join(OUTPUT_FOLDER, "charts")

SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
# ==========================================
# 2. Read Images
# ==========================================


def get_image_files(folder):
    image_files = []
    for filename in os.listdir(folder):
        if filename.lower().endswith(SUPPORTED_FORMATS):
            image_files.append(filename)
    return image_files
# ==========================================
# 3. Extract Image Statistics
# ==========================================


def analyze_image(image_path):
    try:
        with Image.open(image_path) as image:
            # Image dimensions
            width, height = image.size
            # File size in KB
            file_size = os.path.getsize(image_path) / 1024
            # Convert image to RGB
            rgb_image = image.convert("RGB")
            # Convert image to NumPy array
            image_array = np.array(rgb_image)
            # Convert image to grayscale
            gray_image = image.convert("L")
            gray_array = np.array(gray_image)
            # Calculate brightness statistics
            mean_brightness = np.mean(gray_array)
            min_brightness = np.min(gray_array)
            max_brightness = np.max(gray_array)
            # Calculate RGB channel averages
            red_mean = np.mean(image_array[:, :, 0])
            green_mean = np.mean(image_array[:, :, 1])
            blue_mean = np.mean(image_array[:, :, 2])
            # Return image information
            return {
                "filename": os.path.basename(image_path),
                "width": width,
                "height": height,
                "pixels": width * height,
                "file_size_kb": round(file_size, 2),
                "mean_brightness": round(float(mean_brightness), 2),
                "min_brightness": int(min_brightness),
                "max_brightness": int(max_brightness),
                "red_mean": round(float(red_mean), 2),
                "green_mean": round(float(green_mean), 2),
                "blue_mean": round(float(blue_mean), 2)
            }
    except Exception as error:
        print(f"Error reading {image_path}: {error}")
        return None
# ==========================================
# 4. Create DataFrame
# ==========================================


def create_dataframe(image_files):
    data = []
    for filename in image_files:
        image_path = os.path.join(IMAGE_FOLDER, filename)
        image_data = analyze_image(image_path)
        if image_data is not None:
            data.append(image_data)
    dataframe = pd.DataFrame(data)
    return dataframe
# ==========================================
# 5. Dataset Statistics
# ==========================================


def show_statistics(dataframe):
    print("\n========== Dataset Statistics ==========\n")
    print("Total Images:", len(dataframe))
    print("Average Width:", round(dataframe["width"].mean(), 2))
    print("Average Height:", round(dataframe["height"].mean(), 2))
    print("Average Brightness:",
          round(dataframe["mean_brightness"].mean(), 2))
    print("Minimum Brightness:",
          dataframe["mean_brightness"].min())
    print("Maximum Brightness:",
          dataframe["mean_brightness"].max())
    print("Average File Size (KB):",
          round(dataframe["file_size_kb"].mean(), 2))
    print("\n========================================\n")

# ==========================================
# 6. Visualization
# ==========================================


def plot_brightness(dataframe):
    plt.figure(figsize=(10, 5))
    plt.bar(
        dataframe["filename"],
        dataframe["mean_brightness"]
    )
    plt.title("Average Brightness of Images")
    plt.xlabel("Image Name")
    plt.ylabel("Brightness")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_FOLDER, "brightness.png"))
    plt.show()


def plot_brightness_distribution(dataframe):
    plt.figure(figsize=(8, 5))
    plt.hist(
        dataframe["mean_brightness"],
        bins=10,
        edgecolor="black"
    )
    plt.title("Brightness Distribution")
    plt.xlabel("Mean Brightness")
    plt.ylabel("Number of Images")
    plt.tight_layout()
    plt.savefig(
        os.path.join(CHART_FOLDER, "brightness_distribution.png")
    )
    plt.show()


def plot_image_dimensions(dataframe):
    plt.figure(figsize=(8, 5))
    plt.scatter(
        dataframe["width"],
        dataframe["height"]
    )
    plt.title("Image Dimensions")
    plt.xlabel("Width")
    plt.ylabel("Height")
    plt.tight_layout()
    plt.savefig(
        os.path.join(CHART_FOLDER, "image_dimensions.png")
    )
    plt.show()

# ==========================================
# 7. Save Results
# ==========================================


def save_results(dataframe):
    csv_path = os.path.join(OUTPUT_FOLDER, "statistics.csv")
    dataframe.to_csv(csv_path, index=False)
    print("CSV file saved successfully!")
# ==========================================
# 8. Main Function
# ==========================================


def main():
    # Create output directories
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(CHART_FOLDER, exist_ok=True)
    # Check image folder
    if not os.path.isdir(IMAGE_FOLDER):
        print("Image folder does not exist!")
        return
    # Get image files
    image_files = get_image_files(IMAGE_FOLDER)
    if len(image_files) == 0:
        print("No images found!")
        return
    print(f"Found {len(image_files)} images.")
    # Analyze images
    dataframe = create_dataframe(image_files)
    if dataframe.empty:
        print("No valid images could be analyzed!")
        return
    # Display results
    print("\n========== Image Data ==========\n")
    print(dataframe.to_string(index=False))
    # Dataset statistics
    show_statistics(dataframe)
    # Create charts
    plot_brightness(dataframe)
    plot_brightness_distribution(dataframe)
    plot_image_dimensions(dataframe)
    # Save CSV
    save_results(dataframe)
    print("\nProject completed successfully!")


if __name__ == "__main__":
    main()
