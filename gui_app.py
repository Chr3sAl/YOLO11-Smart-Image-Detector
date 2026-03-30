from pathlib import Path
from ultralytics import YOLO
from tkinter import Tk, Label, Button, Text, filedialog, messagebox, Frame
from PIL import Image, ImageTk
import shutil
import os


# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = BASE_DIR / "yolo11n.pt"

INPUT_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# -----------------------------
# App Class
# -----------------------------
class YOLODesktopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO11 Object Detection App")
        self.root.geometry("1100x700")
        self.root.resizable(True, True)

        self.selected_image_path = None
        self.detected_image_path = None

        self.model = None
        self.load_model()

        # Title
        self.title_label = Label(
            root,
            text="YOLO11 Smart Image Detector",
            font=("Arial", 18, "bold")
        )
        self.title_label.pack(pady=10)

        # Buttons
        self.button_frame = Frame(root)
        self.button_frame.pack(pady=10)

        self.select_button = Button(
            self.button_frame,
            text="Select Image",
            width=18,
            command=self.select_image
        )
        self.select_button.grid(row=0, column=0, padx=10)

        self.detect_button = Button(
            self.button_frame,
            text="Run Detection",
            width=18,
            command=self.run_detection
        )
        self.detect_button.grid(row=0, column=1, padx=10)

        self.open_output_button = Button(
            self.button_frame,
            text="Open Output Folder",
            width=18,
            command=self.open_output_folder
        )
        self.open_output_button.grid(row=0, column=2, padx=10)

        # Image display area
        self.image_frame = Frame(root)
        self.image_frame.pack(pady=10)

        self.original_label = Label(self.image_frame, text="Original Image", font=("Arial", 12, "bold"))
        self.original_label.grid(row=0, column=0, padx=20, pady=5)

        self.detected_label = Label(self.image_frame, text="Detected Image", font=("Arial", 12, "bold"))
        self.detected_label.grid(row=0, column=1, padx=20, pady=5)

        self.original_image_panel = Label(self.image_frame, text="No image selected", width=50, height=20, bd=2, relief="groove")
        self.original_image_panel.grid(row=1, column=0, padx=20, pady=5)

        self.detected_image_panel = Label(self.image_frame, text="No detection yet", width=50, height=20, bd=2, relief="groove")
        self.detected_image_panel.grid(row=1, column=1, padx=20, pady=5)

        # Report area
        self.report_label = Label(root, text="Detection Report", font=("Arial", 12, "bold"))
        self.report_label.pack(pady=(15, 5))

        self.report_box = Text(root, height=12, width=110)
        self.report_box.pack(padx=20, pady=5)

    def load_model(self):
        if not MODEL_PATH.exists():
            messagebox.showerror("Model Missing", f"Model not found:\n{MODEL_PATH}")
            self.root.destroy()
            return

        try:
            self.model = YOLO(str(MODEL_PATH))
        except Exception as e:
            messagebox.showerror("Model Error", f"Failed to load model:\n{e}")
            self.root.destroy()

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
                ("All Files", "*.*")
            ]
        )

        if not file_path:
            return

        self.selected_image_path = Path(file_path)

        # Copy selected image into input folder
        destination = INPUT_DIR / self.selected_image_path.name
        shutil.copy(self.selected_image_path, destination)
        self.selected_image_path = destination

        self.display_image(self.selected_image_path, self.original_image_panel)
        self.detected_image_panel.config(image="", text="No detection yet")
        self.report_box.delete("1.0", "end")
        self.report_box.insert("end", f"Selected image:\n{self.selected_image_path.name}\n")

    def run_detection(self):
        if not self.selected_image_path:
            messagebox.showwarning("No Image", "Please select an image first.")
            return

        try:
            results = self.model.predict(
                source=str(self.selected_image_path),
                save=True,
                project=str(OUTPUT_DIR),
                name="predict",
                exist_ok=True
            )

            result = results[0]

            # Output image path
            saved_image = OUTPUT_DIR / "predict" / self.selected_image_path.name
            self.detected_image_path = saved_image

            if saved_image.exists():
                self.display_image(saved_image, self.detected_image_panel)

            # Build report
            counts = {}
            if result.boxes is not None and len(result.boxes) > 0:
                class_ids = result.boxes.cls.tolist()
                class_names = result.names

                for class_id in class_ids:
                    class_name = class_names[int(class_id)]
                    counts[class_name] = counts.get(class_name, 0) + 1

            self.report_box.delete("1.0", "end")
            self.report_box.insert("end", "YOLO11 Detection Report\n")
            self.report_box.insert("end", "=======================\n")
            self.report_box.insert("end", f"Input image: {self.selected_image_path.name}\n\n")

            if counts:
                self.report_box.insert("end", "Detected objects:\n")
                for name, count in counts.items():
                    self.report_box.insert("end", f"- {name}: {count}\n")
            else:
                self.report_box.insert("end", "No objects detected.\n")

            self.report_box.insert("end", f"\nSaved detected image:\n{saved_image}\n")

        except Exception as e:
            messagebox.showerror("Detection Error", f"Something went wrong:\n{e}")

    def display_image(self, image_path, panel):
        try:
            image = Image.open(image_path)
            image.thumbnail((400, 400))
            photo = ImageTk.PhotoImage(image)

            panel.config(image=photo, text="")
            panel.image = photo
        except Exception as e:
            messagebox.showerror("Image Error", f"Could not display image:\n{e}")

    def open_output_folder(self):
        try:
            os.startfile(OUTPUT_DIR)
        except Exception as e:
            messagebox.showerror("Open Folder Error", f"Could not open output folder:\n{e}")


# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    root = Tk()
    app = YOLODesktopApp(root)
    root.mainloop()