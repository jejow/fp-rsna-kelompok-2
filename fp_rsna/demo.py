import argparse
from functools import partial
import json
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from zipfile import BadZipFile

from PIL import Image, ImageOps, ImageTk
import torch

from bone_age import load_estimator, predict_image


OUTPUTS = Path(__file__).resolve().parent / "hasil"
EXAMPLES = OUTPUTS / "examples"
EXPERIMENT_MODELS = OUTPUTS.parent / "eksperimen_model" / "hasil" / "models"
BEST_MODEL_DIR = OUTPUTS.parents[1] / "model-terbaik"
MODEL_PRESETS = {
    "baseline": (OUTPUTS / "model_final.pt", "MobileNet baseline RSNA"),
    "ensemble": (None, "Ensemble ResNet50 + ConvNeXt dengan atlas"),
    "bram-ensemble": (None, "Ensemble ResNet50 + dua ConvNeXt dengan atlas"),
}
BACKGROUND = "#0d1725"
PANEL = "#172538"
PREVIEW = "#09111d"
PRIMARY = "#eaf2fa"
SECONDARY = "#a8bacd"
ACCENT = "#88e0cb"
BUTTON = "#1c705f"
SEX_CODES = {"Perempuan": 0, "Laki-laki": 1}


def decimal_months(value):
    return f"{value:.1f}".replace(".", ",")


class BoneAgeDemo:
    def __init__(self, root, predict, use_sex, model_name="MobileNetV3-Small"):
        self.root, self.predict, self.use_sex = root, predict, use_sex
        self.model_name = model_name
        self.image = None
        self.photo = None
        self.reference = None
        self.sex_choice = tk.StringVar()
        self.example_choice = tk.StringVar()
        self.estimate = tk.StringVar(value="—")
        self.status = tk.StringVar(value="Pilih rontgen tangan untuk mulai.")
        self.reference_text = tk.StringVar()

        example_file = EXAMPLES / "examples.json"
        examples = json.loads(example_file.read_text(encoding="utf-8")) if example_file.is_file() else []
        self.examples = {f"Contoh RSNA {i}": record for i, record in enumerate(examples, start=1)}

        root.title("Estimasi Usia Tulang · Kelompok 2")
        root.configure(bg=BACKGROUND)
        root.geometry("920x580")
        root.minsize(850, 550)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        header = tk.Frame(root, bg=BACKGROUND)
        header.grid(row=0, column=0, sticky="ew", padx=30, pady=(22, 16))
        self.label(header, "Estimasi usia tulang", 26, background=BACKGROUND, bold=True).pack(anchor="w")
        self.label(header, "Rontgen tangan  •  Komputasi Biomedik Kelompok 2", 11,
                   color=SECONDARY, background=BACKGROUND).pack(anchor="w", pady=(4, 0))

        body = tk.Frame(root, bg=BACKGROUND)
        body.grid(row=1, column=0, sticky="nsew", padx=30, pady=(0, 26))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=PANEL, padx=16, pady=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.label(left, "Citra rontgen", 13, bold=True).pack(anchor="w", pady=(0, 9))
        self.preview = tk.Label(left, bg=PREVIEW, fg=SECONDARY, text="Pratinjau citra",
                                font=("Segoe UI", 12), anchor="center")
        self.preview.pack(fill="both", expand=True)

        right = tk.Frame(body, bg=PANEL, padx=22, pady=17)
        right.grid(row=0, column=1, sticky="nsew")
        tk.Button(
            right, text="Pilih file rontgen", command=self.pick_file, bg=BUTTON,
            activebackground=BUTTON, fg="white", activeforeground="white",
            font=("Segoe UI", 11, "bold"), relief="flat", padx=15, pady=7,
        ).pack(fill="x", anchor="w")

        if self.examples:
            selector = ttk.Combobox(
                right, textvariable=self.example_choice, values=list(self.examples), state="readonly"
            )
            selector.pack(fill="x", pady=(9, 0))
            selector.bind("<<ComboboxSelected>>", lambda _: self.open_example())

        if self.use_sex:
            self.label(right, "Jenis kelamin pada anotasi", 10, color=SECONDARY).pack(anchor="w", pady=(17, 4))
            sex_dropdown = ttk.Combobox(
                right, textvariable=self.sex_choice, values=list(SEX_CODES), state="readonly"
            )
            sex_dropdown.pack(fill="x")
            sex_dropdown.bind("<<ComboboxSelected>>", lambda _: self.evaluate())

        tk.Frame(right, height=1, bg="#41566a").pack(fill="x", pady=(18, 13))
        self.label(right, "Estimasi model", 11, color=SECONDARY).pack(anchor="w")
        tk.Label(
            right, textvariable=self.estimate, bg=PANEL, fg=ACCENT,
            font=("Segoe UI", 31, "bold"), anchor="w",
        ).pack(fill="x", pady=(2, 4))
        tk.Label(
            right, textvariable=self.reference_text, bg=PANEL, fg=PRIMARY,
            font=("Segoe UI", 10), wraplength=315, justify="left", anchor="w",
        ).pack(fill="x", pady=(2, 6))
        tk.Label(
            right, textvariable=self.status, bg=PANEL, fg=SECONDARY,
            font=("Segoe UI", 10), wraplength=315, justify="left", anchor="w",
        ).pack(fill="x")
        if examples:
            self.example_choice.set(next(iter(self.examples)))
            self.open_example()

    @staticmethod
    def label(parent, text, size, color=PRIMARY, background=PANEL, bold=False):
        return tk.Label(
            parent, text=text, bg=background, fg=color,
            font=("Segoe UI", size, "bold" if bold else "normal"), anchor="w",
        )

    def pick_file(self):
        path = filedialog.askopenfilename(
            title="Pilih citra rontgen tangan",
            filetypes=[("Citra", "*.png *.jpg *.jpeg *.tif *.tiff"), ("Semua file", "*.*")],
        )
        if path:
            self.example_choice.set("")
            self.show_image(Path(path))

    def open_example(self):
        record = self.examples[self.example_choice.get()]
        self.show_image(EXAMPLES / record["file"], record)

    def show_image(self, path, record=None):
        try:
            with Image.open(path) as source:
                image = source.copy()
        except (OSError, ValueError, Image.DecompressionBombError):
            self.image, self.photo, self.reference = None, None, None
            self.preview.configure(image="", text="Pratinjau citra")
            self.estimate.set("—")
            self.reference_text.set("")
            self.status.set("File gagal dibaca. Pilih citra PNG, JPEG, atau TIFF yang valid.")
            return
        self.image = image
        self.reference = None if record is None else record["reference_months"]
        self.sex_choice.set("" if record is None else list(SEX_CODES)[record["male"]])
        display = ImageOps.contain(image.convert("L"), (398, 348), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(display, master=self.root)
        self.preview.configure(image=self.photo, text="")
        self.evaluate()

    def evaluate(self):
        if self.image is None:
            return
        male = SEX_CODES.get(self.sex_choice.get())
        if self.use_sex and male is None:
            self.estimate.set("—")
            self.reference_text.set("")
            self.status.set("Pilih jenis kelamin untuk menghitung estimasi.")
            return
        try:
            predicted = self.predict(self.image, male)
        except (ValueError, FloatingPointError, RuntimeError) as error:
            self.estimate.set("—")
            self.reference_text.set("")
            self.status.set(str(error))
            return
        self.estimate.set(f"{decimal_months(predicted)} bulan")
        self.status.set(f"Demo pendidikan  •  {self.model_name}")
        if self.reference is None:
            self.reference_text.set("")
        else:
            gap = abs(predicted - self.reference)
            self.reference_text.set(
                f"Referensi RSNA {decimal_months(self.reference)} bulan\n"
                f"Selisih absolut {decimal_months(gap)} bulan"
            )


def main():
    parser = argparse.ArgumentParser(description="Demo pendidikan untuk estimasi usia tulang pada rontgen tangan.")
    parser.add_argument("--model", choices=MODEL_PRESETS, default="baseline",
                        help="Pilih checkpoint yang digunakan untuk menghitung semua prediksi.")
    parser.add_argument("--checkpoint", type=Path, help="Lokasi checkpoint atau kandidat.zip.")
    parser.add_argument("--bram-dir", type=Path, default=BEST_MODEL_DIR, help="Folder hasil ekstraksi model-terbaik-rsna.zip.")
    parser.add_argument("--continuous", action="store_true", help="Gunakan prediksi kontinu pada model bram-ensemble.")
    args = parser.parse_args()
    if args.continuous and args.model != "bram-ensemble":
        parser.error("--continuous memerlukan --model bram-ensemble.")
    checkpoint, model_name = MODEL_PRESETS[args.model]
    torch.set_num_threads(2)
    root = tk.Tk()
    try:
        if args.model in {"ensemble", "bram-ensemble"}:
            sys.path.insert(0, str(EXPERIMENT_MODELS.parents[1] / "06_upgrade"))
            if args.model == "bram-ensemble":
                from predict_bram_ensemble import BramCampaignEstimator
                checkpoint = args.bram_dir
                estimator = BramCampaignEstimator.from_release(checkpoint, campaign=args.checkpoint,
                                                               use_atlas=not args.continuous)
                if args.continuous:
                    model_name = "Ensemble ResNet50 + dua ConvNeXt"
            else:
                from predict_campaign import CampaignEstimator, default_campaign_archive
                checkpoint = args.checkpoint or default_campaign_archive()
                estimator = CampaignEstimator(checkpoint)
            predict, use_sex = estimator.predict, True
        else:
            checkpoint = args.checkpoint or checkpoint
            model, payload = load_estimator(checkpoint)
            predict, use_sex = partial(predict_image, model, payload), payload["use_sex"]
    except (OSError, ValueError, RuntimeError, KeyError, ImportError, BadZipFile) as error:
        root.withdraw()
        messagebox.showerror("Model belum dapat dimuat", f"Periksa checkpoint {checkpoint}.\n{error}", parent=root)
        root.destroy()
        return
    BoneAgeDemo(root, predict, use_sex, model_name)
    root.mainloop()


if __name__ == "__main__":
    main()
