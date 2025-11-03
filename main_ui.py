# main_ui.py
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import queue
import cv2
from PIL import Image, ImageTk
import time

from detect_engine import Detector

# global detector (load once to save time)
DET = None

class ANPRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ANPR — YOLOv8 + PaddleOCR")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.detector = None
        self.worker_thread = None
        self.stop_event = None
        self.frame_queue = queue.Queue(maxsize=2)  # holds frames for GUI
        self.plates_queue = queue.Queue(maxsize=10)  # holds recognized plate strings

        self.build_ui()

    def build_ui(self):
        frm = ttk.Frame(self.root, padding=8)
        frm.grid(row=0, column=0, sticky="nsew")

        # Buttons frame
        btn_frame = ttk.Frame(frm)
        btn_frame.grid(row=0, column=0, sticky="w", pady=6)

        self.live_btn = ttk.Button(btn_frame, text="Detect Live", command=self.start_live)
        self.live_btn.grid(row=0, column=0, padx=4)

        self.video_btn = ttk.Button(btn_frame, text="Detect Video File", command=self.select_and_start_video)
        self.video_btn.grid(row=0, column=1, padx=4)

        self.stop_btn = ttk.Button(btn_frame, text="Stop", command=self.stop_detection, state="disabled")
        self.stop_btn.grid(row=0, column=2, padx=4)

        self.db_btn = ttk.Button(btn_frame, text="Show Database", command=self.show_db)
        self.db_btn.grid(row=0, column=3, padx=4)

        # Canvas for video
        self.canvas = tk.Canvas(frm, width=900, height=540, bg="black")
        self.canvas.grid(row=1, column=0, pady=6)

        # Right side: list of recognized plates
        right = ttk.Frame(frm)
        right.grid(row=1, column=1, padx=8, sticky="n")
        ttk.Label(right, text="Recognized Plates (recent)").pack(anchor="w")
        self.plates_listbox = tk.Listbox(right, width=30, height=20)
        self.plates_listbox.pack(pady=6)

        # status bar
        self.status = tk.StringVar(value="Ready")
        ttk.Label(frm, textvariable=self.status).grid(row=2, column=0, sticky="w", pady=4)

        # schedule UI update loop
        self.update_ui()

    def ensure_detector(self):
        global DET
        if DET is None:
            self.status.set("Loading models (this may take a while)...")
            self.root.update_idletasks()
            DET = Detector()
        self.detector = DET

    def start_live(self):
        self.ensure_detector()
        # start processing camera (index 0)
        self.start_processing(0)

    def select_and_start_video(self):
        self.ensure_detector()
        path = filedialog.askopenfilename(title="Select video file", filetypes=[("MP4 files","*.mp4"),("All files","*.*")])
        if not path:
            return
        self.start_processing(path)

    def start_processing(self, source):
        # disable buttons
        self.live_btn.config(state="disabled")
        self.video_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.stop_event = threading.Event()

        def frame_callback(frame_bgr, recognized):
            # push frame (convert BGR->RGB->PIL)
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            # annotate timestamp
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame_bgr, ts, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            self.frame_queue.put(frame_bgr)

            # push plates into plates_queue
            for r in recognized:
                try:
                    self.plates_queue.put_nowait((r["plate"], r["vehicle_class"], time.strftime("%Y-%m-%d %H:%M:%S")))
                except queue.Full:
                    pass

        # run detector in separate thread
        self.worker_thread = threading.Thread(target=self.detector.process_stream, args=(source, frame_callback, self.stop_event), daemon=True)
        self.worker_thread.start()
        self.status.set("Running - press Stop to end")

    def stop_detection(self):
        if self.stop_event:
            self.stop_event.set()
        self.status.set("Stopping...")
        # restore buttons
        self.live_btn.config(state="normal")
        self.video_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status.set("Stopped")

    def update_ui(self):
        # update frame from queue
        try:
            frame = self.frame_queue.get_nowait()
        except queue.Empty:
            frame = None

        if frame is not None:
            # convert to ImageTk
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            im_pil = Image.fromarray(img)
            # resize to canvas while keeping aspect
            canvas_w = int(self.canvas['width'])
            canvas_h = int(self.canvas['height'])
            im_pil = im_pil.resize((canvas_w, canvas_h))
            imgtk = ImageTk.PhotoImage(image=im_pil)
            # keep a reference to avoid GC
            self.canvas.imgtk = imgtk
            self.canvas.create_image(0, 0, anchor="nw", image=imgtk)

        # update plates listbox
        try:
            while True:
                plate, cls, ts = self.plates_queue.get_nowait()
                entry = f"{ts} | {plate} | {cls}"
                # avoid duplicates at top
                if self.plates_listbox.size() == 0 or self.plates_listbox.get(0) != entry:
                    self.plates_listbox.insert(0, entry)
                    # keep listbox to 200 entries
                    if self.plates_listbox.size() > 200:
                        self.plates_listbox.delete(200, tk.END)
        except queue.Empty:
            pass

        # schedule next UI update
        self.root.after(30, self.update_ui)

    def show_db(self):
        # open view_records.py window
        try:
            import view_records
            view_records.show_records()
        except Exception as e:
            messagebox.showerror("Error", f"Could not open DB viewer: {e}")

    def on_close(self):
        # stop background thread if running
        if messagebox.askokcancel("Quit", "Do you want to quit?"):
            if self.stop_event:
                self.stop_event.set()
            self.root.destroy()

def run_app():
    root = tk.Tk()
    app = ANPRApp(root)
    root.mainloop()

if __name__ == "__main__":
    run_app()
