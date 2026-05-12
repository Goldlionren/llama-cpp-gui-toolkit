import json
import os
import platform
import shlex
import subprocess
import sys
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional


APP_TITLE = "llama.cpp GUI Launcher"
CONFIG_FILENAME = "llama_cpp_gui_config.json"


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
    flag_true: Optional[str] = None
    flag_false: Optional[str] = None
    help_text: str = ""


PARAM_SPECS: List[ParamSpec] = [
    # Core model/server
    ParamSpec("model", "Model GGUF file", "--model", "file", "", True, filetypes=[("GGUF model", "*.gguf"), ("All files", "*.*")]),
    ParamSpec("alias", "Model alias", "--alias", "text", ""),
    ParamSpec("host", "Host / bind IP", "--host", "text", "127.0.0.1", True),
    ParamSpec("port", "Port", "--port", "text", "8080", True),
    ParamSpec("api_key", "API key", "--api-key", "text", ""),
    ParamSpec("api_key_file", "API key file", "--api-key-file", "file", "", filetypes=[("Text files", "*.txt"), ("All files", "*.*")]),
    ParamSpec("log_file", "Log file", "--log-file", "file", "", filetypes=[("Log files", "*.log"), ("All files", "*.*")]),

    # Context and batching
    ParamSpec("ctx_size", "Context size", "--ctx-size", "text", "65536", True),
    ParamSpec("n_predict", "Predict tokens", "--n-predict", "text", "-1"),
    ParamSpec("parallel", "Parallel slots", "--parallel", "text", "1", True),
    ParamSpec("batch_size", "Batch size", "--batch-size", "text", "2048", True),
    ParamSpec("ubatch_size", "uBatch size", "--ubatch-size", "text", "512", True),
    ParamSpec("threads", "CPU threads", "--threads", "text", "-1"),
    ParamSpec("threads_batch", "CPU threads batch", "--threads-batch", "text", "-1"),
    ParamSpec("threads_http", "HTTP threads", "--threads-http", "text", "-1"),
    ParamSpec("timeout", "Server timeout seconds", "--timeout", "text", "600"),

    # GPU/offload
    ParamSpec("gpu_layers", "GPU layers", "--n-gpu-layers", "combo", "all", True, ["auto", "all", "0", "8", "16", "32", "64", "99"]),
    ParamSpec("device", "Device list", "--device", "text", "", False),
    ParamSpec("split_mode", "Split mode", "--split-mode", "combo", "layer", False, ["none", "layer", "row", "tensor"]),
    ParamSpec("tensor_split", "Tensor split", "--tensor-split", "text", "", False),
    ParamSpec("main_gpu", "Main GPU index", "--main-gpu", "text", "0", False),
    ParamSpec("fit", "Auto fit VRAM", "--fit", "combo", "on", False, ["on", "off"]),
    ParamSpec("fit_target", "Fit target MiB", "--fit-target", "text", "1024", False),
    ParamSpec("flash_attn", "Flash Attention", "--flash-attn", "combo", "auto", True, ["auto", "on", "off"]),
    ParamSpec("kv_offload", "KV cache offload", widget="flag", default="enable", enabled_default=False, options=["enable", "disable"], flag_true="--kv-offload", flag_false="--no-kv-offload"),
    ParamSpec("cache_type_k", "KV cache K type", "--cache-type-k", "combo", "q8_0", True, ["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"]),
    ParamSpec("cache_type_v", "KV cache V type", "--cache-type-v", "combo", "q8_0", True, ["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"]),
    ParamSpec("op_offload", "Op offload", widget="flag", default="enable", enabled_default=False, options=["enable", "disable"], flag_true="--op-offload", flag_false="--no-op-offload"),
    ParamSpec("no_host", "No host buffer", widget="flag", default="enable", enabled_default=False, options=["enable"], flag_true="--no-host"),

    # Memory / runtime
    ParamSpec("mmap", "Memory map model", widget="flag", default="enable", enabled_default=False, options=["enable", "disable"], flag_true="--mmap", flag_false="--no-mmap"),
    ParamSpec("mlock", "Lock model in RAM", widget="flag", default="enable", enabled_default=False, options=["enable"], flag_true="--mlock"),
    ParamSpec("cont_batching", "Continuous batching", widget="flag", default="enable", enabled_default=False, options=["enable", "disable"], flag_true="--cont-batching", flag_false="--no-cont-batching"),
    ParamSpec("cache_prompt", "Prompt cache", widget="flag", default="enable", enabled_default=False, options=["enable", "disable"], flag_true="--cache-prompt", flag_false="--no-cache-prompt"),
    ParamSpec("cache_reuse", "Cache reuse chunk", "--cache-reuse", "text", "0", False),
    ParamSpec("perf", "Performance timings", widget="flag", default="enable", enabled_default=False, options=["enable", "disable"], flag_true="--perf", flag_false="--no-perf"),

    # Chat/template
    ParamSpec("jinja", "Jinja chat template", widget="flag", default="enable", enabled_default=False, options=["enable", "disable"], flag_true="--jinja", flag_false="--no-jinja"),
    ParamSpec("reasoning", "Reasoning", "--reasoning", "combo", "auto", False, ["auto", "on", "off"]),
    ParamSpec("reasoning_format", "Reasoning format", "--reasoning-format", "combo", "auto", False, ["auto", "none", "deepseek", "deepseek-legacy"]),
    ParamSpec("reasoning_budget", "Reasoning budget", "--reasoning-budget", "text", "-1", False),
    ParamSpec("chat_template", "Chat template", "--chat-template", "text", "", False),
    ParamSpec("chat_template_file", "Chat template file", "--chat-template-file", "file", "", False, filetypes=[("Template files", "*.jinja *.txt"), ("All files", "*.*")]),
    ParamSpec("chat_template_kwargs", "Chat template kwargs JSON", "--chat-template-kwargs", "text", "", False),

    # Multimodal / LoRA / speculative
    ParamSpec("mmproj", "MMProj file", "--mmproj", "file", "", False, filetypes=[("GGUF projector", "*.gguf"), ("All files", "*.*")]),
    ParamSpec("mmproj_offload", "MMProj offload", widget="flag", default="enable", enabled_default=False, options=["enable", "disable"], flag_true="--mmproj-offload", flag_false="--no-mmproj-offload"),
    ParamSpec("lora", "LoRA file(s)", "--lora", "file", "", False, filetypes=[("LoRA files", "*.gguf *.bin *.safetensors"), ("All files", "*.*")]),
    ParamSpec("model_draft", "Draft model", "--model-draft", "file", "", False, filetypes=[("GGUF model", "*.gguf"), ("All files", "*.*")]),
    ParamSpec("spec_type", "Speculative type", "--spec-type", "combo", "none", False, ["none", "ngram-cache", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod"]),

    # Server features
    ParamSpec("webui", "Web UI", widget="flag", default="enable", enabled_default=False, options=["enable", "disable"], flag_true="--webui", flag_false="--no-webui"),
    ParamSpec("embedding", "Embedding mode", widget="flag", default="enable", enabled_default=False, options=["enable"], flag_true="--embedding"),
    ParamSpec("rerank", "Reranking endpoint", widget="flag", default="enable", enabled_default=False, options=["enable"], flag_true="--rerank"),
    ParamSpec("metrics", "Metrics endpoint", widget="flag", default="enable", enabled_default=False, options=["enable"], flag_true="--metrics"),
    ParamSpec("props", "Props endpoint", widget="flag", default="enable", enabled_default=False, options=["enable"], flag_true="--props"),
    ParamSpec("tools", "Built-in tools", "--tools", "text", "", False),
    ParamSpec("sleep_idle", "Sleep idle seconds", "--sleep-idle-seconds", "text", "-1", False),

    # Escape hatch
    ParamSpec("extra_args", "Extra arguments", widget="raw", default="", enabled_default=False),
]


EXECUTABLE_NAMES = [
    "llama-server.exe",
    "llama-cli.exe",
    "llama-bench.exe",
    "llama-server",
    "llama-cli",
    "llama-bench",
]


def is_windows() -> bool:
    return platform.system().lower().startswith("win")


def quote_arg(arg: str) -> str:
    if arg is None:
        return ""
    arg = str(arg)
    if is_windows():
        # subprocess.list2cmdline gives Windows-compatible quoting.
        return subprocess.list2cmdline([arg])
    return shlex.quote(arg)


def split_raw_args(raw: str) -> List[str]:
    raw = raw.strip()
    if not raw:
        return []
    if is_windows():
        # For an escape-hatch field, keep Windows raw arguments unchanged.
        return [raw]
    return shlex.split(raw)


def app_config_path() -> Path:
    if is_windows():
        base = os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / "llama_cpp_gui_launcher" / CONFIG_FILENAME
    return Path.home() / ".config" / "llama_cpp_gui_launcher" / CONFIG_FILENAME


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
        # Works on Windows. On Linux, users can use the scrollbar.
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


class ParamRow:
    def __init__(self, parent, spec: ParamSpec, row_index: int, on_change_callback):
        self.spec = spec
        self.enabled_var = tk.BooleanVar(value=spec.enabled_default)
        self.value_var = tk.StringVar(value=spec.default)
        self.on_change_callback = on_change_callback

        self.enabled_check = ttk.Checkbutton(parent, variable=self.enabled_var, command=self.on_change_callback)
        self.enabled_check.grid(row=row_index, column=0, sticky="w", padx=(6, 6), pady=3)

        self.label = ttk.Label(parent, text=spec.label)
        self.label.grid(row=row_index, column=1, sticky="w", padx=(0, 8), pady=3)

        self.value_frame = ttk.Frame(parent)
        self.value_frame.grid(row=row_index, column=2, sticky="ew", padx=(0, 6), pady=3)
        parent.grid_columnconfigure(2, weight=1)

        self._build_value_widget()
        self.value_var.trace_add("write", lambda *_: self.on_change_callback())

    def _build_value_widget(self):
        if self.spec.widget == "combo":
            self.widget = ttk.Combobox(self.value_frame, textvariable=self.value_var, values=self.spec.options, state="normal")
            self.widget.pack(fill="x", expand=True)
        elif self.spec.widget == "flag":
            self.widget = ttk.Combobox(self.value_frame, textvariable=self.value_var, values=self.spec.options, state="readonly")
            self.widget.pack(fill="x", expand=True)
        elif self.spec.widget in {"file", "folder"}:
            entry = ttk.Entry(self.value_frame, textvariable=self.value_var)
            entry.pack(side="left", fill="x", expand=True)
            button = ttk.Button(self.value_frame, text="Browse", command=self._browse)
            button.pack(side="left", padx=(6, 0))
            self.widget = entry
        else:
            self.widget = ttk.Entry(self.value_frame, textvariable=self.value_var)
            self.widget.pack(fill="x", expand=True)

    def _browse(self):
        if self.spec.widget == "folder":
            chosen = filedialog.askdirectory(title=f"Select {self.spec.label}")
        else:
            chosen = filedialog.askopenfilename(title=f"Select {self.spec.label}", filetypes=self.spec.filetypes or [("All files", "*.*")])
        if chosen:
            self.value_var.set(chosen)
            self.enabled_var.set(True)
            self.on_change_callback()

    def get_state(self) -> Dict[str, object]:
        return {
            "enabled": self.enabled_var.get(),
            "value": self.value_var.get(),
        }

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
            return split_raw_args(value)

        if spec.widget == "flag":
            if value == "enable" and spec.flag_true:
                return [spec.flag_true]
            if value == "disable" and spec.flag_false:
                return [spec.flag_false]
            return []

        if not spec.flag:
            return []

        if value == "":
            return []

        return [spec.flag, value]


class LlamaCppLauncherApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1180x820")
        self.process: Optional[subprocess.Popen] = None

        self.llama_dir_var = tk.StringVar()
        self.exe_var = tk.StringVar()
        self.command_preview_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Ready")
        self.param_rows: Dict[str, ParamRow] = {}

        self._build_ui()
        self._load_config()
        self._refresh_command_preview()

    def _build_ui(self):
        root_frame = ttk.Frame(self.root, padding=10)
        root_frame.pack(fill="both", expand=True)

        folder_frame = ttk.LabelFrame(root_frame, text="1. llama.cpp folder and executable")
        folder_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(folder_frame, text="llama.cpp folder").grid(row=0, column=0, padx=6, pady=6, sticky="w")
        ttk.Entry(folder_frame, textvariable=self.llama_dir_var).grid(row=0, column=1, padx=6, pady=6, sticky="ew")
        ttk.Button(folder_frame, text="Browse", command=self._browse_llama_folder).grid(row=0, column=2, padx=6, pady=6)
        ttk.Button(folder_frame, text="Rescan EXEs", command=self._scan_executables).grid(row=0, column=3, padx=6, pady=6)

        ttk.Label(folder_frame, text="Executable").grid(row=1, column=0, padx=6, pady=6, sticky="w")
        self.exe_combo = ttk.Combobox(folder_frame, textvariable=self.exe_var, values=[], state="normal")
        self.exe_combo.grid(row=1, column=1, padx=6, pady=6, sticky="ew")
        ttk.Button(folder_frame, text="Browse EXE", command=self._browse_executable).grid(row=1, column=2, padx=6, pady=6)
        folder_frame.grid_columnconfigure(1, weight=1)

        params_frame = ttk.LabelFrame(root_frame, text="2. Parameters")
        params_frame.pack(fill="both", expand=True, pady=(0, 10))

        header = ttk.Frame(params_frame)
        header.pack(fill="x")
        ttk.Label(header, text="Use", width=6).grid(row=0, column=0, padx=(6, 6), sticky="w")
        ttk.Label(header, text="Parameter", width=28).grid(row=0, column=1, sticky="w")
        ttk.Label(header, text="Value", width=70).grid(row=0, column=2, sticky="w")

        scroll = ScrollableFrame(params_frame)
        scroll.pack(fill="both", expand=True)

        for idx, spec in enumerate(PARAM_SPECS):
            self.param_rows[spec.key] = ParamRow(scroll.scrollable_frame, spec, idx, self._refresh_command_preview)

        preview_frame = ttk.LabelFrame(root_frame, text="3. Command preview")
        preview_frame.pack(fill="x", pady=(0, 10))
        self.preview_text = tk.Text(preview_frame, height=5, wrap="word")
        self.preview_text.pack(fill="x", padx=6, pady=6)
        self.preview_text.configure(state="disabled")

        buttons_frame = ttk.Frame(root_frame)
        buttons_frame.pack(fill="x")
        ttk.Button(buttons_frame, text="Save .bat", command=self._save_bat).pack(side="left", padx=(0, 6))
        ttk.Button(buttons_frame, text="Run", command=self._run).pack(side="left", padx=6)
        ttk.Button(buttons_frame, text="Stop", command=self._stop).pack(side="left", padx=6)
        ttk.Button(buttons_frame, text="Save GUI Config", command=self._save_config).pack(side="right", padx=6)
        ttk.Button(buttons_frame, text="Load GUI Config", command=self._load_config_dialog).pack(side="right", padx=6)

        status = ttk.Label(root_frame, textvariable=self.status_var, anchor="w")
        status.pack(fill="x", pady=(8, 0))

    def _browse_llama_folder(self):
        chosen = filedialog.askdirectory(title="Select llama.cpp folder")
        if chosen:
            self.llama_dir_var.set(chosen)
            self._scan_executables()
            self._refresh_command_preview()

    def _browse_executable(self):
        chosen = filedialog.askopenfilename(
            title="Select llama.cpp executable",
            filetypes=[("Executable", "*.exe"), ("All files", "*.*")],
        )
        if chosen:
            self.exe_var.set(chosen)
            self._refresh_command_preview()

    def _scan_executables(self):
        folder = self.llama_dir_var.get().strip()
        if not folder or not Path(folder).exists():
            messagebox.showwarning("Folder not found", "Please select a valid llama.cpp folder first.")
            return

        root = Path(folder)
        found: List[str] = []

        common_dirs = [
            root,
            root / "build" / "bin" / "Release",
            root / "build" / "bin" / "Debug",
            root / "build" / "bin",
            root / "bin",
        ]

        for d in common_dirs:
            if d.exists():
                for name in EXECUTABLE_NAMES:
                    p = d / name
                    if p.exists() and str(p) not in found:
                        found.append(str(p))

        # Limited recursive scan. Avoid walking extremely deep repos unnecessarily.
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
                if f in EXECUTABLE_NAMES:
                    p = str(current_path / f)
                    if p not in found:
                        found.append(p)

        self.exe_combo.configure(values=found)
        preferred = next((p for p in found if Path(p).name.lower().startswith("llama-server")), None)
        if preferred:
            self.exe_var.set(preferred)
        elif found:
            self.exe_var.set(found[0])

        self.status_var.set(f"Found {len(found)} executable(s).")
        self._refresh_command_preview()

    def _get_executable(self) -> str:
        exe = self.exe_var.get().strip()
        if not exe:
            raise ValueError("No executable selected.")
        if not Path(exe).exists():
            raise ValueError(f"Executable not found: {exe}")
        return exe

    def _build_argv(self) -> List[str]:
        exe = self._get_executable()
        argv = [exe]
        for row in self.param_rows.values():
            argv.extend(row.build_args())
        return argv

    def _build_command_line(self) -> str:
        argv = self._build_argv()
        rendered: List[str] = []
        for item in argv:
            # Raw extra args may arrive as a single chunk beginning with --.
            if " " in item and item.strip().startswith("--") and "\"" not in item:
                rendered.append(item)
            else:
                rendered.append(quote_arg(item))
        return " ".join(rendered)

    def _refresh_command_preview(self):
        try:
            cmd = self._build_command_line()
        except Exception as exc:
            cmd = f"<incomplete> {exc}"

        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("1.0", cmd)
        self.preview_text.configure(state="disabled")

    def _save_bat(self):
        try:
            exe = self._get_executable()
            cmd = self._build_command_line()
        except Exception as exc:
            messagebox.showerror("Cannot build command", str(exc))
            return

        default_name = "run_llama_server.bat" if is_windows() else "run_llama_server.sh"
        path = filedialog.asksaveasfilename(
            title="Save launcher script",
            defaultextension=".bat" if is_windows() else ".sh",
            initialfile=default_name,
            filetypes=[("Batch file", "*.bat"), ("Shell script", "*.sh"), ("All files", "*.*")],
        )
        if not path:
            return

        exe_dir = str(Path(exe).parent)
        if is_windows():
            content = (
                "@echo off\n"
                "chcp 65001 >nul\n"
                "title llama.cpp server\n"
                f"cd /d {quote_arg(exe_dir)}\n"
                "echo ============================================================\n"
                "echo Starting llama.cpp\n"
                "echo ============================================================\n"
                f"echo {cmd}\n"
                "echo.\n"
                f"{cmd}\n"
                "echo.\n"
                "echo ============================================================\n"
                "echo llama.cpp exited with errorlevel %ERRORLEVEL%\n"
                "echo ============================================================\n"
                "pause\n"
            )
        else:
            content = (
                "#!/usr/bin/env bash\n"
                "set -e\n"
                f"cd {quote_arg(exe_dir)}\n"
                "echo '============================================================'\n"
                "echo 'Starting llama.cpp'\n"
                "echo '============================================================'\n"
                f"echo {quote_arg(cmd)}\n"
                f"{cmd}\n"
            )

        Path(path).write_text(content, encoding="utf-8")
        if not is_windows():
            os.chmod(path, 0o755)
        self.status_var.set(f"Saved script: {path}")
        self._save_config(silent=True)

    def _run(self):
        if self.process and self.process.poll() is None:
            messagebox.showinfo("Already running", "A llama.cpp process is already running from this GUI.")
            return

        try:
            argv = self._build_argv()
        except Exception as exc:
            messagebox.showerror("Cannot run", str(exc))
            return

        exe_dir = str(Path(argv[0]).parent)
        try:
            if is_windows():
                self.process = subprocess.Popen(argv, cwd=exe_dir, creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                self.process = subprocess.Popen(argv, cwd=exe_dir)
            self.status_var.set(f"Running PID {self.process.pid}")
            self._save_config(silent=True)
        except Exception as exc:
            messagebox.showerror("Run failed", str(exc))

    def _stop(self):
        if not self.process or self.process.poll() is not None:
            self.status_var.set("No running process started by this GUI.")
            return
        try:
            self.process.terminate()
            self.status_var.set("Terminate signal sent.")
        except Exception as exc:
            messagebox.showerror("Stop failed", str(exc))

    def _collect_config(self) -> Dict[str, object]:
        return {
            "llama_dir": self.llama_dir_var.get(),
            "exe": self.exe_var.get(),
            "params": {key: row.get_state() for key, row in self.param_rows.items()},
        }

    def _apply_config(self, data: Dict[str, object]):
        if not isinstance(data, dict):
            return
        self.llama_dir_var.set(str(data.get("llama_dir", "")))
        self.exe_var.set(str(data.get("exe", "")))
        params = data.get("params", {})
        if isinstance(params, dict):
            for key, state in params.items():
                row = self.param_rows.get(key)
                if row:
                    row.set_state(state)
        if self.llama_dir_var.get().strip() and Path(self.llama_dir_var.get().strip()).exists():
            # Repopulate dropdown but preserve configured exe if present.
            old_exe = self.exe_var.get()
            try:
                self._scan_executables()
                if old_exe:
                    self.exe_var.set(old_exe)
            except Exception:
                pass
        self._refresh_command_preview()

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
    LlamaCppLauncherApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
