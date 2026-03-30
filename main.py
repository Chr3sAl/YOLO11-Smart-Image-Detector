from pathlib import Path
from ultralytics import YOLO
import shutil

# Paths
BASE_DIR = Path(__file__).parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
IMAGE_PATH = INPUT_DIR / "test.jpg"
MODEL_PATH = "yolo11n.pt"

# Create output folder if it doesn't exist
OUTPUT_DIR.mkdir(exist_ok=True)

# Check image exists
if not IMAGE_PATH.exists():
    print(f"Image not found: {IMAGE_PATH}")
    print("Put an image named 'test.jpg' inside the input folder.")
    exit()

# Load model
model = YOLO(MODEL_PATH)

# Run prediction
results = model.predict(source=str(IMAGE_PATH), save=True, project=str(BASE_DIR), name="runs_real", exist_ok=True)

result = results[0]

# Count detected objects
counts = {}
if result.boxes is not None:
    class_ids = result.boxes.cls.tolist()
    class_names = result.names

    for class_id in class_ids:
        class_name = class_names[int(class_id)]
        counts[class_name] = counts.get(class_name, 0) + 1

# Path of saved annotated image
saved_image = BASE_DIR / "runs_real" / "test.jpg"
final_image = OUTPUT_DIR / "detected_test.jpg"

if saved_image.exists():
    shutil.copy(saved_image, final_image)

# Save summary report
report_path = OUTPUT_DIR / "report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("YOLO Detection Report\n")
    f.write("=====================\n")
    f.write(f"Input image: {IMAGE_PATH.name}\n\n")

    if counts:
        f.write("Detected objects:\n")
        for name, count in counts.items():
            f.write(f"- {name}: {count}\n")
    else:
        f.write("No objects detected.\n")

print("Done")
print(f"Detected image saved to: {final_image}")
print(f"Report saved to: {report_path}")