import os
import sys
import shutil
import subprocess
from pathlib import Path
from collections import Counter

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageTk
from ultralytics import YOLO
from tkinter.scrolledtext import ScrolledText


class YOLODetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO11 Smart Image Detector")
        self.root.geometry("1600x980")
        self.root.minsize(1200, 800)

        self.current_image_path = None
        self.detected_image_path = None
        self.last_report_text = ""
        self.output_dir = Path("output")
        self.output_dir.mkdir(exist_ok=True)

        self.supported_models = [
            "yolo11n.pt",
            "yolo11s.pt",
            "yolo11m.pt",
            "yolo11l.pt",
            "yolo11x.pt",
        ]

        self._build_ui()

    def _build_ui(self):
        self.root.grid_rowconfigure(2, weight=1)
        self.root.grid_rowconfigure(3, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        title_label = tk.Label(
            self.root,
            text="YOLO11 Smart Image Detector",
            font=("Arial", 28, "bold"),
        )
        title_label.grid(row=0, column=0, pady=(20, 10), sticky="n")

        self._build_top_controls()
        self._build_image_panels()
        self._build_report_panel()

    def _build_top_controls(self):
        controls_frame = tk.Frame(self.root)
        controls_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        controls_frame.grid_columnconfigure(0, weight=1)

        buttons_frame = tk.Frame(controls_frame)
        buttons_frame.pack(pady=(0, 15))

        btn_width = 18

        ttk.Button(
            buttons_frame,
            text="Select Image",
            width=btn_width,
            command=self.select_image
        ).grid(row=0, column=0, padx=8)

        ttk.Button(
            buttons_frame,
            text="Run Detection",
            width=btn_width,
            command=self.run_detection
        ).grid(row=0, column=1, padx=8)

        ttk.Button(
            buttons_frame,
            text="Open Output Folder",
            width=btn_width,
            command=self.open_output_folder
        ).grid(row=0, column=2, padx=8)

        ttk.Button(
            buttons_frame,
            text="Save Report",
            width=btn_width,
            command=self.save_report
        ).grid(row=0, column=3, padx=8)

        settings_frame = tk.Frame(controls_frame)
        settings_frame.pack(fill="x", padx=20)

        # Model
        tk.Label(settings_frame, text="Model:", font=("Arial", 12, "bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=4
        )
        self.model_var = tk.StringVar(value="yolo11x.pt")
        self.model_combo = ttk.Combobox(
            settings_frame,
            textvariable=self.model_var,
            values=self.supported_models,
            width=14,
            state="readonly"
        )
        self.model_combo.grid(row=0, column=1, sticky="w", padx=(0, 25), pady=4)

        # Confidence
        tk.Label(settings_frame, text="Confidence:", font=("Arial", 12, "bold")).grid(
            row=0, column=2, sticky="w", padx=(0, 8), pady=4
        )
        self.conf_var = tk.DoubleVar(value=0.20)
        self.conf_value_label = tk.Label(settings_frame, text="0.20", width=5)
        self.conf_value_label.grid(row=0, column=3, sticky="w", pady=4)

        self.conf_scale = tk.Scale(
            settings_frame,
            from_=0.05,
            to=0.95,
            resolution=0.01,
            orient="horizontal",
            length=180,
            variable=self.conf_var,
            command=self.update_conf_label
        )
        self.conf_scale.grid(row=0, column=4, sticky="w", padx=(0, 25), pady=4)

        # Image Size
        tk.Label(settings_frame, text="Image Size:", font=("Arial", 12, "bold")).grid(
            row=0, column=5, sticky="w", padx=(0, 8), pady=4
        )
        self.imgsz_var = tk.StringVar(value="1280")
        self.imgsz_combo = ttk.Combobox(
            settings_frame,
            textvariable=self.imgsz_var,
            values=["640", "960", "1280", "1536", "1920"],
            width=10,
            state="readonly"
        )
        self.imgsz_combo.grid(row=0, column=6, sticky="w", padx=(0, 25), pady=4)

        # IoU
        tk.Label(settings_frame, text="IoU:", font=("Arial", 12, "bold")).grid(
            row=0, column=7, sticky="w", padx=(0, 8), pady=4
        )
        self.iou_var = tk.DoubleVar(value=0.45)
        self.iou_value_label = tk.Label(settings_frame, text="0.45", width=5)
        self.iou_value_label.grid(row=0, column=8, sticky="w", pady=4)

        self.iou_scale = tk.Scale(
            settings_frame,
            from_=0.10,
            to=0.95,
            resolution=0.01,
            orient="horizontal",
            length=180,
            variable=self.iou_var,
            command=self.update_iou_label
        )
        self.iou_scale.grid(row=0, column=9, sticky="w", padx=(0, 20), pady=4)

        # Checkbuttons
        self.augment_var = tk.BooleanVar(value=True)
        self.agnostic_nms_var = tk.BooleanVar(value=False)

        ttk.Checkbutton(
            settings_frame,
            text="Augment",
            variable=self.augment_var
        ).grid(row=1, column=1, sticky="w", pady=(8, 0))

        ttk.Checkbutton(
            settings_frame,
            text="Agnostic NMS",
            variable=self.agnostic_nms_var
        ).grid(row=1, column=4, sticky="w", pady=(8, 0))

    def _build_image_panels(self):
        images_frame = tk.Frame(self.root)
        images_frame.grid(row=2, column=0, padx=20, pady=10, sticky="nsew")
        images_frame.grid_columnconfigure(0, weight=1)
        images_frame.grid_columnconfigure(1, weight=1)
        images_frame.grid_rowconfigure(1, weight=1)

        tk.Label(
            images_frame,
            text="Original Image",
            font=("Arial", 18, "bold")
        ).grid(row=0, column=0, pady=(0, 10))

        tk.Label(
            images_frame,
            text="Detected Image",
            font=("Arial", 18, "bold")
        ).grid(row=0, column=1, pady=(0, 10))

        self.original_frame = tk.Frame(images_frame, bd=2, relief="groove", bg="#dddddd")
        self.original_frame.grid(row=1, column=0, padx=15, sticky="nsew")

        self.detected_frame = tk.Frame(images_frame, bd=2, relief="groove", bg="#dddddd")
        self.detected_frame.grid(row=1, column=1, padx=15, sticky="nsew")

        self.original_label = tk.Label(
            self.original_frame,
            text="No image selected",
            font=("Arial", 14),
            bg="#f2f2f2"
        )
        self.original_label.pack(fill="both", expand=True)

        self.detected_label = tk.Label(
            self.detected_frame,
            text="No detection yet",
            font=("Arial", 14),
            bg="#f2f2f2"
        )
        self.detected_label.pack(fill="both", expand=True)

    def _build_report_panel(self):
        report_container = tk.Frame(self.root)
        report_container.grid(row=3, column=0, padx=20, pady=(5, 20), sticky="nsew")
        report_container.grid_rowconfigure(1, weight=1)
        report_container.grid_columnconfigure(0, weight=1)

        tk.Label(
            report_container,
            text="Detection Report",
            font=("Arial", 18, "bold")
        ).grid(row=0, column=0, pady=(0, 10), sticky="n")

        self.report_text = ScrolledText(
            report_container,
            wrap="word",
            font=("Consolas", 11),
            height=14
        )
        self.report_text.grid(row=1, column=0, sticky="nsew")
        self.report_text.insert("1.0", "Detection report will appear here.\n")
        self.report_text.config(state="disabled")

    def update_conf_label(self, _=None):
        self.conf_value_label.config(text=f"{self.conf_var.get():.2f}")

    def update_iou_label(self, _=None):
        self.iou_value_label.config(text=f"{self.iou_var.get():.2f}")

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All Files", "*.*")
            ]
        )
        if not file_path:
            return

        self.current_image_path = file_path
        self.display_image(file_path, self.original_label)
        self.clear_detected_preview()
        self.set_report("Image selected successfully.\n\nNow click 'Run Detection'.")

    def display_image(self, image_path, label_widget):
        try:
            img = Image.open(image_path).convert("RGB")

            frame = label_widget.master
            frame.update_idletasks()

            max_width = max(frame.winfo_width() - 10, 500)
            max_height = max(frame.winfo_height() - 10, 500)

            if max_width < 100 or max_height < 100:
                max_width = 650
                max_height = 520

            img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)

            photo = ImageTk.PhotoImage(img)
            label_widget.config(image=photo, text="")
            label_widget.image = photo
        except Exception as e:
            messagebox.showerror("Image Error", f"Could not display image:\n{e}")

    def clear_detected_preview(self):
        self.detected_label.config(text="No detection yet", image="", bg="#f2f2f2")
        self.detected_label.image = None
        self.detected_image_path = None

    def run_detection(self):
        if not self.current_image_path:
            messagebox.showwarning("No Image", "Please select an image first.")
            return

        try:
            self.set_report("Running detection...\nPlease wait.")
            self.root.update_idletasks()

            model_name = self.model_var.get().strip()
            model = YOLO(model_name)

            results = model.predict(
                source=self.current_image_path,
                conf=self.conf_var.get(),
                iou=self.iou_var.get(),
                imgsz=int(self.imgsz_var.get()),
                augment=self.augment_var.get(),
                agnostic_nms=self.agnostic_nms_var.get(),
                save=True,
                project=str(self.output_dir),
                name="predict",
                exist_ok=True
            )

            if not results:
                self.set_report("No results returned by YOLO.")
                return

            result = results[0]

            source_name = Path(self.current_image_path).name
            detected_path = self.output_dir / "predict" / source_name

            if not detected_path.exists():
                jpg_alt = detected_path.with_suffix(".jpg")
                png_alt = detected_path.with_suffix(".png")
                if jpg_alt.exists():
                    detected_path = jpg_alt
                elif png_alt.exists():
                    detected_path = png_alt

            if detected_path.exists():
                self.detected_image_path = str(detected_path)
                self.display_image(self.detected_image_path, self.detected_label)
            else:
                self.clear_detected_preview()

            report = self.generate_report(result, model_name)
            self.last_report_text = report
            self.set_report(report)

        except Exception as e:
            messagebox.showerror("Detection Error", f"Detection failed:\n{e}")
            self.set_report(f"Detection failed:\n\n{e}")

    def generate_report(self, result, model_name):
        boxes = result.boxes
        lines = []

        lines.append("=" * 80)
        lines.append("YOLO11 DETECTION REPORT")
        lines.append("=" * 80)
        lines.append(f"Image: {Path(self.current_image_path).name}")
        lines.append(f"Model: {model_name}")
        lines.append(f"Confidence Threshold: {self.conf_var.get():.2f}")
        lines.append(f"IoU Threshold: {self.iou_var.get():.2f}")
        lines.append(f"Image Size: {self.imgsz_var.get()}")
        lines.append(f"Augment: {self.augment_var.get()}")
        lines.append(f"Agnostic NMS: {self.agnostic_nms_var.get()}")
        lines.append("")

        if boxes is None or len(boxes) == 0:
            lines.append("No objects detected.")
            lines.append("")
            lines.append("Suggestions:")
            lines.append("- Lower confidence a bit, like 0.15 or 0.10")
            lines.append("- Try a larger model")
            lines.append("- Try a clearer image")
            return "\n".join(lines)

        names = result.names
        detections = []
        counts = Counter()

        for i, box in enumerate(boxes):
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            class_name = names.get(cls_id, str(cls_id))

            counts[class_name] += 1
            detections.append({
                "index": i + 1,
                "class_name": class_name,
                "confidence": conf,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "width": x2 - x1,
                "height": y2 - y1
            })

        lines.append(f"Total Detections: {len(detections)}")
        lines.append("")

        lines.append("OBJECT COUNTS")
        lines.append("-" * 80)
        for cls_name, count in counts.most_common():
            lines.append(f"{cls_name}: {count}")
        lines.append("")

        lines.append("DETAILED DETECTIONS")
        lines.append("-" * 80)
        for d in sorted(detections, key=lambda x: x["confidence"], reverse=True):
            lines.append(f"#{d['index']}")
            lines.append(f"  Class      : {d['class_name']}")
            lines.append(f"  Confidence : {d['confidence']:.2f}")
            lines.append(
                f"  Box        : x1={d['x1']:.1f}, y1={d['y1']:.1f}, x2={d['x2']:.1f}, y2={d['y2']:.1f}"
            )
            lines.append(
                f"  Size       : width={d['width']:.1f}, height={d['height']:.1f}"
            )
            lines.append("")

        lines.append("TIPS")
        lines.append("-" * 80)
        lines.append("If detections are missing or wrong:")
        lines.append("- Lower confidence to 0.10 or 0.15")
        lines.append("- Increase image size to 1536 or 1920")
        lines.append("- Try yolo11x.pt for stronger detection")
        lines.append("- Turn Augment on for harder images")
        lines.append("- Slightly lower IoU if overlapping objects disappear")

        return "\n".join(lines)

    def set_report(self, text):
        self.report_text.config(state="normal")
        self.report_text.delete("1.0", tk.END)
        self.report_text.insert("1.0", text)
        self.report_text.see("1.0")
        self.report_text.config(state="disabled")
        self.last_report_text = text

    def open_output_folder(self):
        folder = self.output_dir / "predict"
        folder.mkdir(parents=True, exist_ok=True)

        try:
            if sys.platform.startswith("win"):
                os.startfile(folder)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception as e:
            messagebox.showerror("Folder Error", f"Could not open folder:\n{e}")

    def save_report(self):
        if not self.last_report_text.strip():
            messagebox.showwarning("No Report", "There is no report to save yet.")
            return

        file_path = filedialog.asksaveasfilename(
            title="Save Detection Report",
            defaultextension=".txt",
            filetypes=[
                ("Text Files", "*.txt"),
                ("All Files", "*.*")
            ]
        )
        if not file_path:
            return

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(self.last_report_text)
            messagebox.showinfo("Saved", "Report saved successfully.")
        except Exception as e:
            messagebox.showerror("Save Error", f"Could not save report:\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = YOLODetectorApp(root)
    root.mainloop()