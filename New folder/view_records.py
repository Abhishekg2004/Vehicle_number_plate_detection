# view_records.py
import tkinter as tk
from tkinter import ttk
from db import PlateDB

def show_records():
    db = PlateDB()
    records = list(db.col.find().sort("date", -1).limit(500))

    win = tk.Toplevel()
    win.title("Saved ANPR Records")
    frame = ttk.Frame(win, padding=8)
    frame.pack(fill="both", expand=True)

    cols = ("_id", "plate", "vehicle_class", "date")
    tree = ttk.Treeview(frame, columns=cols, show="headings")
    for c in cols:
        tree.heading(c, text=c)
        tree.column(c, width=200)
    tree.pack(fill="both", expand=True)

    for r in records:
        tree.insert("", "end", values=(str(r.get("_id")), r.get("plate"), r.get("vehicle_class"), str(r.get("date"))))

    # simple search box
    search_frame = ttk.Frame(win, padding=4)
    search_frame.pack(fill="x")
    ttk.Label(search_frame, text="Search plate:").pack(side="left")
    s_var = tk.StringVar()
    ent = ttk.Entry(search_frame, textvariable=s_var)
    ent.pack(side="left", padx=6)

    def search():
        q = s_var.get().strip().upper()
        if not q:
            return
        for i in tree.get_children():
            tree.delete(i)
        recs = list(db.col.find({"plate": {"$regex": q}}).sort("date", -1).limit(500))
        for r in recs:
            tree.insert("", "end", values=(str(r.get("_id")), r.get("plate"), r.get("vehicle_class"), str(r.get("date"))))

    ttk.Button(search_frame, text="Search", command=search).pack(side="left", padx=4)
