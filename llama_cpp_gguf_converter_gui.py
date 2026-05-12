import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional


APP_TITLE = "llama.cpp GGUF Converter GUI"
CONFIG_FILENAME = "llama_cpp_gguf_converter_config.json"


CONVERT_SCRIPT_NAMES = [
    "convert_hf_to_gguf.py",
    "convert_lora_to_gguf.py",
    "convert_llama_ggml_to_gguf.py",
]

QUANTIZE_EXE_NAMES = [
    "llama-quantize.exe",
    "quantize.exe",
    "llama-quantize",
    "quantize",
]

OUTTYPE_OPTIONS = ["auto", "f32", "f16", "bf16", "q8_0", "tq1_0", "tq2_0"]

QUANT_TYPE_OPTIONS = [
    "Q2_K",
    "Q3_K_S",
    "Q3_K_M",
    "Q3_K_L",
    "Q4_0",
    "Q4_1",
    "Q4_K_S",
    "Q4_K_M",
    "Q5_0",
    "Q5_1",
    "Q5_K_S",
    "Q5_K_M",
    "Q6_K",
    "Q8_0",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ3_XXS",
    "IQ3_XS",
    "IQ3_S",
    "IQ4_NL",
    "IQ4_XS",
    "F16",
    "BF16",
    "F32",
    "COPY",
]


@dataclass
class ParamSpec:
    key: str
    label: str
    flag: Optional[str] = None
    widget: str = "text"  # text, combo, file, folder, flag, raw
    default: str = ""
    enabled_default: bool = False
    options: List[str] = field(default_factory=list)
    filetypes: List[tuple] = field(default_factory=list)
    help_text: str = ""


PARAM_SPECS: List[ParamSpec] = [
    ParamSpec("outtype", "Convert outtype", "--outtype", "combo", "auto", True, OUTTYPE_OPTIONS),
    ParamSpec("model_name", "Model name", "--model-name", "text", "", False),
    ParamSpec("vocab_only", "Vocab only", "--vocab-only", "flag", "enable", False, ["enable"]),
    ParamSpec("bigendian", "Big endian", "--bigendian", "flag", "enable", False, ["enable"]),
    ParamSpec("use_temp_file", "Use temp file", "--use-temp-file", "flag", "enable", False, ["enable"]),
    ParamSpec("no_lazy", "No lazy / higher RAM", "--no-lazy", "flag", "enable", False, ["enable"]),
    ParamSpec("verbose", "Verbose", "--verbose", "flag", "enable", False, ["enable"]),
    ParamSpec("split_max_tensors", "Split max tensors", "--split-max-tensors", "text", "0", False),
    ParamSpec("split_max_size", "Split max size", "--split-max-size", "text", "0", False),
    ParamSpec("dry_run", "Dry run", "--dry-run", "flag", "enable", False, ["enable"]),
    ParamSpec("no_tensor_first_split", "No tensor first split", "--no-tensor-first-split", "flag", "enable", False, ["enable"]),
    ParamSpec("metadata", "Metadata override JSON", "--metadata", "file", "", False, filetypes=[("JSON files", "*.json"), ("All files", "*.*")]),
    ParamSpec("print_supported_models", "Print supported models", "--print-supported-models", "flag", "enable", False, ["enable"]),
    ParamSpec("remote", "Remote HF repo ID mode", "--remote", "flag", "enable", False, ["enable"]),
    ParamSpec("mmproj", "Convert as MMProj", "--mmproj", "flag", "enable", False, ["enable"]),
    ParamSpec("mistral_format", "Mistral format", "--mistral-format", "flag", "enable", False, ["enable"]),
    ParamSpec("disable_mistral_community_chat_template", "Disable Mistral community chat template", "--disable-mistral-community-chat-template", "flag", "enable", False, ["enable"]),
    ParamSpec("sentence_transformers_dense_modules", "SentenceTransformers dense modules", "--sentence-transformers-dense-modules", "flag", "enable", False, ["enable"]),
    ParamSpec("fuse_gate_up_exps", "Fuse gate/up experts", "--fuse-gate-up-exps", "flag", "enable", False, ["enable"]),
    ParamSpec("extra_args", "Extra convert arguments", widget="raw", default="", enabled_default=False),
]


def is_windows() -> bool:
    return platform.system().lower().startswith("win")


def quote_arg(arg: str) -> str:
    arg = str(arg)
    if is_windows():
        return subprocess.list2cmdline([arg])
    import shlex
    return shlex.quote(arg)


def app_config_path() -> Path:
    if is_windows():
        base = os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / "llama_cpp_gguf_converter_gui" / CONFIG_FILENAME
    return Path.home() / ".config" / "llama_cpp_gguf_converter_gui" / CONFIG_FILENAME


def default_python_exe() -> str:
    return sys.executable or "python"


def looks_like_hf_model_folder(folder: str) -> bool:
    p = Path(folder)
    if not p.exists() or not p.is_dir():
        return False
    markers = ["config.json", "tokenizer.json", "tokenizer.model", "model.safetensors.index.json", "pytorch_model.bin.index.json"]
    if any((p / marker).exists() for marker in markers):
        return True
    if list(p.glob("*.safetensors")) or list(p.glob("pytorch_model*.bin")):
        return True
    return False


class ScrollableFrame(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas_window = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.bind("<Configure>", self._resize_inner)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _resize_inner(self, event):
        self.canvas.itemconfigure(self.canvas_window, width=event.width)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


class ParamRow:
    def __init__(self, parent, spec: ParamSpec, row_index: int, on_change_callback):
        self.spec = spec
        self.enabled_var = tk.BooleanVar(value=spec.enabled_default)
        self.value_var = tk.StringVar(value=spec.default)
        self.on_change_callback = on_change_callback

        ttk.Checkbutton(parent, variable=self.enabled_var, command=self.on_change_callback).grid(
            row=row_index, column=0, sticky="w", padx=(6, 6), pady=3
        )
        ttk.Label(parent, text=spec.label).grid(row=row_index, column=1, sticky="w", padx=(0, 8), pady=3)

        value_frame = ttk.Frame(parent)
        value_frame.grid(row=row_index, column=2, sticky="ew", padx=(0, 6), pady=3)
        parent.grid_columnconfigure(2, weight=1)

        if spec.widget == "combo":
            self.widget = ttk.Combobox(value_frame, textvariable=self.value_var, values=spec.options, state="normal")
            self.widget.pack(fill="x", expand=True)
        elif spec.widget == "flag":
            self.widget = ttk.Combobox(value_frame, textvariable=self.value_var, values=spec.options, state="readonly")
            self.widget.pack(fill="x", expand=True)
        elif spec.widget in {"file", "folder"}:
            self.widget = ttk.Entry(value_frame, textvariable=self.value_var)
            self.widget.pack(side="left", fill="x", expand=True)
            ttk.Button(value_frame, text="Browse", command=self._browse).pack(side="left", padx=(6, 0))
        else:
            self.widget = ttk.Entry(value_frame, textvariable=self.value_var)
            self.widget.pack(fill="x", expand=True)

        self.value_var.trace_add("write", lambda *_: self.on_change_callback())

    def _browse(self):
        if self.spec.widget == "folder":
            chosen = filedialog.askdirectory(title=f"Select {self.spec.label}")
        else:
            chosen = filedialog.askopenfilename(
                title=f"Select {self.spec.label}",
                filetypes=self.spec.filetypes or [("All files", "*.*")],
            )
        if chosen:
            self.value_var.set(chosen)
            self.enabled_var.set(True)
            self.on_change_callback()

    def get_state(self) -> Dict[str, object]:
        return {"enabled": self.enabled_var.get(), "value": self.value_var.get()}

    def set_state(self, state: Dict[str, object]):
        if not isinstance(state, dict):
            return
        if "enabled" in state:
            self.enabled_var.set(bool(state["enabled"]))
        if "value" in state:
            self.value_var.set(str(state["value"]))

    def build_args(self) -> List[str]:
        if not self.enabled_var.get():
            return []
        value = self.value_var.get().strip()
        spec = self.spec

        if spec.widget == "raw":
            return [value] if value else []
        if spec.widget == "flag":
            return [spec.flag] if spec.flag else []
        if not spec.flag or value == "":
            return []
        return [spec.flag, value]


class GGUFConverterApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1220x900")

        self.llama_dir_var = tk.StringVar()
        self.python_exe_var = tk.StringVar(value=default_python_exe())
        self.convert_script_var = tk.StringVar()
        self.quantize_exe_var = tk.StringVar()

        self.source_model_var = tk.StringVar()
        self.target_folder_var = tk.StringVar()
        self.output_filename_var = tk.StringVar()
        self.override_outfile_var = tk.BooleanVar(value=False)
        self.explicit_outfile_var = tk.StringVar()

        self.enable_quant_var = tk.BooleanVar(value=False)
        self.quant_type_var = tk.StringVar(value="Q4_K_M")
        self.quant_output_filename_var = tk.StringVar()
        self.allow_requantize_var = tk.BooleanVar(value=False)
        self.quant_extra_args_var = tk.StringVar()

        self.status_var = tk.StringVar(value="Ready")
        self.param_rows: Dict[str, ParamRow] = {}

        self._build_ui()
        self._load_config()
        self._refresh_preview()

    def _build_ui(self):
        root_frame = ttk.Frame(self.root, padding=10)
        root_frame.pack(fill="both", expand=True)

        top_frame = ttk.LabelFrame(root_frame, text="1. llama.cpp folder and tools")
        top_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(top_frame, text="llama.cpp folder").grid(row=0, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(top_frame, textvariable=self.llama_dir_var).grid(row=0, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(top_frame, text="Browse", command=self._browse_llama_folder).grid(row=0, column=2, padx=6, pady=5)
        ttk.Button(top_frame, text="Rescan", command=self._scan_tools).grid(row=0, column=3, padx=6, pady=5)

        ttk.Label(top_frame, text="Python exe").grid(row=1, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(top_frame, textvariable=self.python_exe_var).grid(row=1, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(top_frame, text="Browse", command=self._browse_python).grid(row=1, column=2, padx=6, pady=5)
        ttk.Button(top_frame, text="Install requirements", command=self._save_requirements_bat).grid(row=1, column=3, padx=6, pady=5)

        ttk.Label(top_frame, text="Convert script").grid(row=2, column=0, sticky="w", padx=6, pady=5)
        self.convert_combo = ttk.Combobox(top_frame, textvariable=self.convert_script_var, values=[], state="normal")
        self.convert_combo.grid(row=2, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(top_frame, text="Browse", command=self._browse_convert_script).grid(row=2, column=2, padx=6, pady=5)

        ttk.Label(top_frame, text="Quantize exe").grid(row=3, column=0, sticky="w", padx=6, pady=5)
        self.quantize_combo = ttk.Combobox(top_frame, textvariable=self.quantize_exe_var, values=[], state="normal")
        self.quantize_combo.grid(row=3, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(top_frame, text="Browse", command=self._browse_quantize_exe).grid(row=3, column=2, padx=6, pady=5)
        top_frame.grid_columnconfigure(1, weight=1)

        path_frame = ttk.LabelFrame(root_frame, text="2. Source model and target GGUF path")
        path_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(path_frame, text="Source HF model folder / repo ID").grid(row=0, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(path_frame, textvariable=self.source_model_var).grid(row=0, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(path_frame, text="Browse folder", command=self._browse_source_model).grid(row=0, column=2, padx=6, pady=5)

        ttk.Label(path_frame, text="Target GGUF folder").grid(row=1, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(path_frame, textvariable=self.target_folder_var).grid(row=1, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(path_frame, text="Browse", command=self._browse_target_folder).grid(row=1, column=2, padx=6, pady=5)

        ttk.Label(path_frame, text="Base GGUF filename").grid(row=2, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(path_frame, textvariable=self.output_filename_var).grid(row=2, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(path_frame, text="Auto name", command=self._auto_fill_names).grid(row=2, column=2, padx=6, pady=5)

        ttk.Checkbutton(path_frame, text="Override --outfile manually", variable=self.override_outfile_var, command=self._refresh_preview).grid(
            row=3, column=0, sticky="w", padx=6, pady=5
        )
        ttk.Entry(path_frame, textvariable=self.explicit_outfile_var).grid(row=3, column=1, sticky="ew", padx=6, pady=5)
        ttk.Button(path_frame, text="Browse file", command=self._browse_explicit_outfile).grid(row=3, column=2, padx=6, pady=5)
        path_frame.grid_columnconfigure(1, weight=1)

        params_frame = ttk.LabelFrame(root_frame, text="3. Convert parameters")
        params_frame.pack(fill="both", expand=True, pady=(0, 10))

        header = ttk.Frame(params_frame)
        header.pack(fill="x")
        ttk.Label(header, text="Use", width=6).grid(row=0, column=0, padx=(6, 6), sticky="w")
        ttk.Label(header, text="Parameter", width=36).grid(row=0, column=1, sticky="w")
        ttk.Label(header, text="Value", width=72).grid(row=0, column=2, sticky="w")

        scroll = ScrollableFrame(params_frame)
        scroll.pack(fill="both", expand=True)
        for idx, spec in enumerate(PARAM_SPECS):
            self.param_rows[spec.key] = ParamRow(scroll.scrollable_frame, spec, idx, self._refresh_preview)

        quant_frame = ttk.LabelFrame(root_frame, text="4. Optional post-conversion quantization")
        quant_frame.pack(fill="x", pady=(0, 10))

        ttk.Checkbutton(quant_frame, text="Enable quantization after convert", variable=self.enable_quant_var, command=self._refresh_preview).grid(
            row=0, column=0, sticky="w", padx=6, pady=5
        )
        ttk.Label(quant_frame, text="Quant type").grid(row=0, column=1, sticky="e", padx=6, pady=5)
        ttk.Combobox(quant_frame, textvariable=self.quant_type_var, values=QUANT_TYPE_OPTIONS, state="normal").grid(
            row=0, column=2, sticky="ew", padx=6, pady=5
        )
        ttk.Checkbutton(quant_frame, text="Allow requantize", variable=self.allow_requantize_var, command=self._refresh_preview).grid(
            row=0, column=3, sticky="w", padx=6, pady=5
        )

        ttk.Label(quant_frame, text="Quantized GGUF filename").grid(row=1, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(quant_frame, textvariable=self.quant_output_filename_var).grid(row=1, column=1, columnspan=2, sticky="ew", padx=6, pady=5)
        ttk.Button(quant_frame, text="Auto name", command=self._auto_fill_names).grid(row=1, column=3, padx=6, pady=5)

        ttk.Label(quant_frame, text="Extra quantize args").grid(row=2, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(quant_frame, textvariable=self.quant_extra_args_var).grid(row=2, column=1, columnspan=3, sticky="ew", padx=6, pady=5)
        quant_frame.grid_columnconfigure(2, weight=1)

        preview_frame = ttk.LabelFrame(root_frame, text="5. Command preview")
        preview_frame.pack(fill="x", pady=(0, 10))
        self.preview_text = tk.Text(preview_frame, height=8, wrap="word")
        self.preview_text.pack(fill="x", padx=6, pady=6)
        self.preview_text.configure(state="disabled")

        button_frame = ttk.Frame(root_frame)
        button_frame.pack(fill="x")
        ttk.Button(button_frame, text="Save .bat", command=self._save_bat).pack(side="left", padx=(0, 6))
        ttk.Button(button_frame, text="Run", command=self._run).pack(side="left", padx=6)
        ttk.Button(button_frame, text="Save GUI Config", command=self._save_config).pack(side="right", padx=6)
        ttk.Button(button_frame, text="Load GUI Config", command=self._load_config_dialog).pack(side="right", padx=6)

        ttk.Label(root_frame, textvariable=self.status_var, anchor="w").pack(fill="x", pady=(8, 0))

        for var in [
            self.llama_dir_var,
            self.python_exe_var,
            self.convert_script_var,
            self.quantize_exe_var,
            self.source_model_var,
            self.target_folder_var,
            self.output_filename_var,
            self.explicit_outfile_var,
            self.quant_type_var,
            self.quant_output_filename_var,
            self.quant_extra_args_var,
        ]:
            var.trace_add("write", lambda *_: self._refresh_preview())

    def _browse_llama_folder(self):
        chosen = filedialog.askdirectory(title="Select llama.cpp folder")
        if chosen:
            self.llama_dir_var.set(chosen)
            self._scan_tools()
            self._auto_fill_names()

    def _browse_python(self):
        chosen = filedialog.askopenfilename(
            title="Select Python executable",
            filetypes=[("Python executable", "python.exe"), ("Executable", "*.exe"), ("All files", "*.*")],
        )
        if chosen:
            self.python_exe_var.set(chosen)

    def _browse_convert_script(self):
        chosen = filedialog.askopenfilename(
            title="Select convert script",
            filetypes=[("Python files", "*.py"), ("All files", "*.*")],
        )
        if chosen:
            self.convert_script_var.set(chosen)

    def _browse_quantize_exe(self):
        chosen = filedialog.askopenfilename(
            title="Select quantize executable",
            filetypes=[("Executable", "*.exe"), ("All files", "*.*")],
        )
        if chosen:
            self.quantize_exe_var.set(chosen)

    def _browse_source_model(self):
        chosen = filedialog.askdirectory(title="Select source Hugging Face model folder")
        if chosen:
            self.source_model_var.set(chosen)
            if not self.target_folder_var.get().strip():
                self.target_folder_var.set(str(Path(chosen).parent))
            self._auto_fill_names()

    def _browse_target_folder(self):
        chosen = filedialog.askdirectory(title="Select target GGUF folder")
        if chosen:
            self.target_folder_var.set(chosen)
            self._auto_fill_names()

    def _browse_explicit_outfile(self):
        chosen = filedialog.asksaveasfilename(
            title="Select explicit output GGUF file",
            defaultextension=".gguf",
            filetypes=[("GGUF files", "*.gguf"), ("All files", "*.*")],
        )
        if chosen:
            self.explicit_outfile_var.set(chosen)
            self.override_outfile_var.set(True)
            self._refresh_preview()

    def _scan_tools(self):
        folder = self.llama_dir_var.get().strip()
        if not folder or not Path(folder).exists():
            messagebox.showwarning("Folder not found", "Please select a valid llama.cpp folder first.")
            return

        root = Path(folder)
        scripts: List[str] = []
        quantizers: List[str] = []
        search_dirs = [
            root,
            root / "build" / "bin" / "Release",
            root / "build" / "bin" / "Debug",
            root / "build" / "bin",
            root / "bin",
        ]

        for d in search_dirs:
            if d.exists():
                for name in CONVERT_SCRIPT_NAMES:
                    p = d / name
                    if p.exists() and str(p) not in scripts:
                        scripts.append(str(p))
                for name in QUANTIZE_EXE_NAMES:
                    p = d / name
                    if p.exists() and str(p) not in quantizers:
                        quantizers.append(str(p))

        max_depth = 5
        for current, dirs, files in os.walk(root):
            current_path = Path(current)
            try:
                depth = len(current_path.relative_to(root).parts)
            except ValueError:
                depth = 0
            if depth > max_depth:
                dirs[:] = []
                continue
            for f in files:
                if f in CONVERT_SCRIPT_NAMES:
                    p = str(current_path / f)
                    if p not in scripts:
                        scripts.append(p)
                if f in QUANTIZE_EXE_NAMES:
                    p = str(current_path / f)
                    if p not in quantizers:
                        quantizers.append(p)

        self.convert_combo.configure(values=scripts)
        self.quantize_combo.configure(values=quantizers)

        preferred_script = next((p for p in scripts if Path(p).name == "convert_hf_to_gguf.py"), None)
        if preferred_script:
            self.convert_script_var.set(preferred_script)
        elif scripts:
            self.convert_script_var.set(scripts[0])

        preferred_quant = next((p for p in quantizers if Path(p).name.lower().startswith("llama-quantize")), None)
        if preferred_quant:
            self.quantize_exe_var.set(preferred_quant)
        elif quantizers:
            self.quantize_exe_var.set(quantizers[0])

        self.status_var.set(f"Found {len(scripts)} convert script(s), {len(quantizers)} quantizer(s).")
        self._refresh_preview()

    def _get_param_value(self, key: str) -> str:
        row = self.param_rows.get(key)
        return row.value_var.get().strip() if row else ""

    def _auto_fill_names(self):
        source = self.source_model_var.get().strip()
        if not source:
            return

        if Path(source).exists():
            base = Path(source).name
        else:
            base = source.replace("/", "-").replace("\\", "-").replace(":", "-")

        outtype = self._get_param_value("outtype") or "auto"
        clean_base = base.strip().replace(" ", "_") or "model"

        if not self.output_filename_var.get().strip():
            self.output_filename_var.set(f"{clean_base}-{outtype}.gguf")
        else:
            # Refresh only when the current filename still looks auto-generated.
            existing = self.output_filename_var.get().strip()
            if existing.endswith(".gguf") and any(existing.endswith(f"-{x}.gguf") for x in OUTTYPE_OPTIONS):
                self.output_filename_var.set(f"{clean_base}-{outtype}.gguf")

        quant_type = self.quant_type_var.get().strip() or "Q4_K_M"
        if not self.quant_output_filename_var.get().strip():
            self.quant_output_filename_var.set(f"{clean_base}-{quant_type}.gguf")
        else:
            existing_q = self.quant_output_filename_var.get().strip()
            if existing_q.endswith(".gguf") and any(existing_q.endswith(f"-{x}.gguf") for x in QUANT_TYPE_OPTIONS):
                self.quant_output_filename_var.set(f"{clean_base}-{quant_type}.gguf")

        self._refresh_preview()

    def _validate_paths(self, for_run: bool = False):
        python_exe = self.python_exe_var.get().strip()
        script = self.convert_script_var.get().strip()
        source = self.source_model_var.get().strip()
        target = self.target_folder_var.get().strip()

        if not python_exe:
            raise ValueError("Python executable is required.")
        if for_run and not Path(python_exe).exists() and shutil.which(python_exe) is None:
            raise ValueError(f"Python executable not found: {python_exe}")
        if not script or not Path(script).exists():
            raise ValueError(f"Convert script not found: {script}")
        if not source:
            raise ValueError("Source model folder or HF repo ID is required.")

        remote_enabled = self.param_rows["remote"].enabled_var.get()
        if not remote_enabled and for_run and not looks_like_hf_model_folder(source):
            raise ValueError(
                "Source does not look like a local Hugging Face model folder. "
                "If this is a Hugging Face repo ID, enable 'Remote HF repo ID mode'."
            )

        if not target:
            raise ValueError("Target GGUF folder is required.")
        if for_run:
            Path(target).mkdir(parents=True, exist_ok=True)

        if self.enable_quant_var.get():
            quantizer = self.quantize_exe_var.get().strip()
            if not quantizer or not Path(quantizer).exists():
                raise ValueError("Quantization is enabled, but quantize executable was not found.")

    def _base_outfile(self) -> Path:
        if self.override_outfile_var.get() and self.explicit_outfile_var.get().strip():
            return Path(self.explicit_outfile_var.get().strip())
        target = Path(self.target_folder_var.get().strip())
        filename = self.output_filename_var.get().strip() or "model.gguf"
        if not filename.lower().endswith(".gguf"):
            filename += ".gguf"
        return target / filename

    def _quant_outfile(self) -> Path:
        target = Path(self.target_folder_var.get().strip())
        filename = self.quant_output_filename_var.get().strip() or "model-quantized.gguf"
        if not filename.lower().endswith(".gguf"):
            filename += ".gguf"
        return target / filename

    def _build_convert_argv(self) -> List[str]:
        argv = [
            self.python_exe_var.get().strip(),
            self.convert_script_var.get().strip(),
            self.source_model_var.get().strip(),
            "--outfile",
            str(self._base_outfile()),
        ]
        for row in self.param_rows.values():
            # --print-supported-models does not require source model in practice, but keeping source is harmless for normal use.
            argv.extend(row.build_args())
        return [x for x in argv if x != ""]

    def _build_quantize_argv(self) -> List[str]:
        argv = [self.quantize_exe_var.get().strip()]
        if self.allow_requantize_var.get():
            argv.append("--allow-requantize")
        extra = self.quant_extra_args_var.get().strip()
        if extra:
            argv.append(extra)
        argv.extend([str(self._base_outfile()), str(self._quant_outfile()), self.quant_type_var.get().strip() or "Q4_K_M"])
        return [x for x in argv if x != ""]

    def _argv_to_cmdline(self, argv: List[str]) -> str:
        rendered: List[str] = []
        for item in argv:
            # Extra args may be intentionally entered as a raw chunk.
            if item.strip().startswith("--") and " " in item and not Path(item).exists():
                rendered.append(item)
            else:
                rendered.append(quote_arg(item))
        return " ".join(rendered)

    def _build_script_content(self) -> str:
        self._validate_paths(for_run=False)
        convert_cmd = self._argv_to_cmdline(self._build_convert_argv())
        llama_dir = self.llama_dir_var.get().strip()
        workdir = llama_dir if llama_dir and Path(llama_dir).exists() else str(Path(self.convert_script_var.get().strip()).parent)

        lines = [
            "@echo off",
            "chcp 65001 >nul",
            "setlocal EnableExtensions",
            "title llama.cpp GGUF Converter",
            f"cd /d {quote_arg(workdir)}",
            "echo ============================================================",
            "echo llama.cpp GGUF Converter",
            "echo ============================================================",
            "echo.",
            "echo [1/2] Convert Hugging Face model to GGUF",
            f"echo {convert_cmd}",
            convert_cmd,
            "if errorlevel 1 (",
            "  echo.",
            "  echo Convert failed with errorlevel %ERRORLEVEL%",
            "  pause",
            "  exit /b %ERRORLEVEL%",
            ")",
        ]

        if self.enable_quant_var.get():
            quant_cmd = self._argv_to_cmdline(self._build_quantize_argv())
            lines.extend([
                "echo.",
                "echo [2/2] Quantize GGUF",
                f"echo {quant_cmd}",
                quant_cmd,
                "if errorlevel 1 (",
                "  echo.",
                "  echo Quantization failed with errorlevel %ERRORLEVEL%",
                "  pause",
                "  exit /b %ERRORLEVEL%",
                ")",
            ])
        else:
            lines.extend([
                "echo.",
                "echo [2/2] Quantization skipped",
            ])

        lines.extend([
            "echo.",
            "echo ============================================================",
            "echo Done.",
            "echo Base GGUF:",
            f"echo {str(self._base_outfile())}",
        ])
        if self.enable_quant_var.get():
            lines.extend([
                "echo Quantized GGUF:",
                f"echo {str(self._quant_outfile())}",
            ])
        lines.extend([
            "echo ============================================================",
            "pause",
            "endlocal",
        ])
        return "\n".join(lines) + "\n"

    def _refresh_preview(self):
        try:
            script = self._build_script_content()
        except Exception as exc:
            script = f"<incomplete> {exc}"
        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("1.0", script)
        self.preview_text.configure(state="disabled")

    def _save_bat(self):
        try:
            self._validate_paths(for_run=False)
            content = self._build_script_content()
        except Exception as exc:
            messagebox.showerror("Cannot save .bat", str(exc))
            return

        path = filedialog.asksaveasfilename(
            title="Save converter batch file",
            defaultextension=".bat",
            initialfile="convert_to_gguf.bat",
            filetypes=[("Batch file", "*.bat"), ("All files", "*.*")],
        )
        if not path:
            return
        Path(path).write_text(content, encoding="utf-8")
        self.status_var.set(f"Saved batch file: {path}")
        self._save_config(silent=True)

    def _run(self):
        try:
            self._validate_paths(for_run=True)
            content = self._build_script_content()
        except Exception as exc:
            messagebox.showerror("Cannot run", str(exc))
            return

        temp_dir = Path(tempfile.gettempdir()) / "llama_cpp_gguf_converter_gui"
        temp_dir.mkdir(parents=True, exist_ok=True)
        bat_path = temp_dir / "run_convert_to_gguf.bat"
        bat_path.write_text(content, encoding="utf-8")

        try:
            subprocess.Popen(["cmd.exe", "/k", str(bat_path)], creationflags=subprocess.CREATE_NEW_CONSOLE)
            self.status_var.set(f"Started converter batch: {bat_path}")
            self._save_config(silent=True)
        except Exception as exc:
            messagebox.showerror("Run failed", str(exc))

    def _save_requirements_bat(self):
        llama_dir = self.llama_dir_var.get().strip()
        python_exe = self.python_exe_var.get().strip()
        if not llama_dir or not Path(llama_dir).exists():
            messagebox.showerror("llama.cpp folder required", "Select the llama.cpp folder first.")
            return
        req = Path(llama_dir) / "requirements.txt"
        if not req.exists():
            messagebox.showerror("requirements.txt not found", f"Cannot find: {req}")
            return
        if not python_exe:
            messagebox.showerror("Python required", "Select a Python executable first.")
            return

        content = (
            "@echo off\n"
            "chcp 65001 >nul\n"
            "title Install llama.cpp conversion requirements\n"
            f"cd /d {quote_arg(llama_dir)}\n"
            "echo Installing llama.cpp Python requirements...\n"
            f"{quote_arg(python_exe)} -m pip install --upgrade pip\n"
            f"{quote_arg(python_exe)} -m pip install -r {quote_arg(str(req))}\n"
            "echo.\n"
            "echo Done.\n"
            "pause\n"
        )
        path = filedialog.asksaveasfilename(
            title="Save requirements installer batch file",
            defaultextension=".bat",
            initialfile="install_llama_cpp_convert_requirements.bat",
            filetypes=[("Batch file", "*.bat"), ("All files", "*.*")],
        )
        if path:
            Path(path).write_text(content, encoding="utf-8")
            self.status_var.set(f"Saved requirements installer: {path}")

    def _collect_config(self) -> Dict[str, object]:
        return {
            "llama_dir": self.llama_dir_var.get(),
            "python_exe": self.python_exe_var.get(),
            "convert_script": self.convert_script_var.get(),
            "quantize_exe": self.quantize_exe_var.get(),
            "source_model": self.source_model_var.get(),
            "target_folder": self.target_folder_var.get(),
            "output_filename": self.output_filename_var.get(),
            "override_outfile": self.override_outfile_var.get(),
            "explicit_outfile": self.explicit_outfile_var.get(),
            "enable_quant": self.enable_quant_var.get(),
            "quant_type": self.quant_type_var.get(),
            "quant_output_filename": self.quant_output_filename_var.get(),
            "allow_requantize": self.allow_requantize_var.get(),
            "quant_extra_args": self.quant_extra_args_var.get(),
            "params": {key: row.get_state() for key, row in self.param_rows.items()},
        }

    def _apply_config(self, data: Dict[str, object]):
        if not isinstance(data, dict):
            return
        self.llama_dir_var.set(str(data.get("llama_dir", "")))
        self.python_exe_var.set(str(data.get("python_exe", default_python_exe())))
        self.convert_script_var.set(str(data.get("convert_script", "")))
        self.quantize_exe_var.set(str(data.get("quantize_exe", "")))
        self.source_model_var.set(str(data.get("source_model", "")))
        self.target_folder_var.set(str(data.get("target_folder", "")))
        self.output_filename_var.set(str(data.get("output_filename", "")))
        self.override_outfile_var.set(bool(data.get("override_outfile", False)))
        self.explicit_outfile_var.set(str(data.get("explicit_outfile", "")))
        self.enable_quant_var.set(bool(data.get("enable_quant", False)))
        self.quant_type_var.set(str(data.get("quant_type", "Q4_K_M")))
        self.quant_output_filename_var.set(str(data.get("quant_output_filename", "")))
        self.allow_requantize_var.set(bool(data.get("allow_requantize", False)))
        self.quant_extra_args_var.set(str(data.get("quant_extra_args", "")))

        params = data.get("params", {})
        if isinstance(params, dict):
            for key, state in params.items():
                row = self.param_rows.get(key)
                if row:
                    row.set_state(state)

        if self.llama_dir_var.get().strip() and Path(self.llama_dir_var.get().strip()).exists():
            old_script = self.convert_script_var.get()
            old_quant = self.quantize_exe_var.get()
            try:
                self._scan_tools()
                if old_script:
                    self.convert_script_var.set(old_script)
                if old_quant:
                    self.quantize_exe_var.set(old_quant)
            except Exception:
                pass
        self._refresh_preview()

    def _save_config(self, silent: bool = False):
        path = app_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._collect_config(), indent=2, ensure_ascii=False), encoding="utf-8")
        if not silent:
            self.status_var.set(f"Saved GUI config: {path}")

    def _load_config(self):
        path = app_config_path()
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self._apply_config(data)
                self.status_var.set(f"Loaded GUI config: {path}")
            except Exception as exc:
                self.status_var.set(f"Could not load config: {exc}")

    def _load_config_dialog(self):
        path = filedialog.askopenfilename(
            title="Load GUI config",
            filetypes=[("JSON config", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self._apply_config(data)
            self.status_var.set(f"Loaded GUI config: {path}")
        except Exception as exc:
            messagebox.showerror("Load config failed", str(exc))


def main():
    root = tk.Tk()
    try:
        style = ttk.Style(root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except Exception:
        pass
    GGUFConverterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
