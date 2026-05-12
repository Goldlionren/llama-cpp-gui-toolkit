import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional


APP_TITLE = "Hugging Face Model Downloader GUI"
CONFIG_FILENAME = "hf_model_downloader_gui_config.json"


def is_windows() -> bool:
    return os.name == "nt"


def quote_arg(arg: str) -> str:
    arg = str(arg)
    if is_windows():
        return subprocess.list2cmdline([arg])
    import shlex
    return shlex.quote(arg)


def app_config_path() -> Path:
    if is_windows():
        base = os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / "hf_model_downloader_gui" / CONFIG_FILENAME
    return Path.home() / ".config" / "hf_model_downloader_gui" / CONFIG_FILENAME


def sanitize_repo_id(repo_id: str) -> str:
    cleaned = repo_id.strip().replace("\\", "/")
    cleaned = cleaned.strip("/")
    cleaned = cleaned.replace("/", "-")
    cleaned = cleaned.replace(":", "-")
    cleaned = cleaned.replace(" ", "_")
    return cleaned or "downloaded-model"


def split_patterns(text: str) -> Optional[List[str]]:
    text = text.strip()
    if not text:
        return None
    parts: List[str] = []
    for raw in text.replace(";", "\n").replace(",", "\n").splitlines():
        item = raw.strip()
        if item:
            parts.append(item)
    return parts or None


def mask_token(token: str) -> str:
    token = token.strip()
    if not token:
        return ""
    if len(token) <= 10:
        return "********"
    return token[:6] + "..." + token[-4:]


class HFDownloaderApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1100x760")

        self.worker_thread: Optional[threading.Thread] = None
        self.log_queue: queue.Queue[str] = queue.Queue()

        self.python_exe_var = tk.StringVar(value=sys.executable or "python")
        self.repo_id_var = tk.StringVar()
        self.repo_type_var = tk.StringVar(value="model")
        self.revision_var = tk.StringVar(value="main")
        self.download_root_var = tk.StringVar(value=str(Path.home() / "Downloads" / "hf-models"))
        self.local_folder_name_var = tk.StringVar()
        self.local_dir_var = tk.StringVar()
        self.token_var = tk.StringVar()
        self.endpoint_var = tk.StringVar()
        self.allow_patterns_var = tk.StringVar()
        self.ignore_patterns_var = tk.StringVar(value="*.msgpack, *.h5, *.ot, *.onnx")
        self.max_workers_var = tk.StringVar(value="8")
        self.use_hf_transfer_var = tk.BooleanVar(value=True)
        self.force_download_var = tk.BooleanVar(value=False)
        self.resume_download_var = tk.BooleanVar(value=True)
        self.local_files_only_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Ready")

        self._build_ui()
        self._load_config()
        self._refresh_local_dir()
        self._refresh_command_preview()
        self.root.after(200, self._poll_log_queue)

    def _build_ui(self):
        frame = ttk.Frame(self.root, padding=10)
        frame.pack(fill="both", expand=True)

        top = ttk.LabelFrame(frame, text="1. Python and Hugging Face dependency")
        top.pack(fill="x", pady=(0, 10))
        ttk.Label(top, text="Python exe").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(top, textvariable=self.python_exe_var).grid(row=0, column=1, sticky="ew", padx=6, pady=6)
        ttk.Button(top, text="Browse", command=self._browse_python).grid(row=0, column=2, padx=6, pady=6)
        ttk.Button(top, text="Install dependency", command=self._install_dependency).grid(row=0, column=3, padx=6, pady=6)
        ttk.Button(top, text="Check dependency", command=self._check_dependency).grid(row=0, column=4, padx=6, pady=6)
        top.grid_columnconfigure(1, weight=1)

        source = ttk.LabelFrame(frame, text="2. Remote model and local download path")
        source.pack(fill="x", pady=(0, 10))

        ttk.Label(source, text="Remote repo ID").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(source, textvariable=self.repo_id_var).grid(row=0, column=1, columnspan=3, sticky="ew", padx=6, pady=6)
        ttk.Button(source, text="Auto local name", command=self._auto_local_name).grid(row=0, column=4, padx=6, pady=6)

        ttk.Label(source, text="Repo type").grid(row=1, column=0, sticky="w", padx=6, pady=6)
        ttk.Combobox(source, textvariable=self.repo_type_var, values=["model", "dataset", "space"], state="readonly").grid(row=1, column=1, sticky="ew", padx=6, pady=6)
        ttk.Label(source, text="Revision / branch").grid(row=1, column=2, sticky="e", padx=6, pady=6)
        ttk.Entry(source, textvariable=self.revision_var).grid(row=1, column=3, sticky="ew", padx=6, pady=6)

        ttk.Label(source, text="Download root folder").grid(row=2, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(source, textvariable=self.download_root_var).grid(row=2, column=1, columnspan=3, sticky="ew", padx=6, pady=6)
        ttk.Button(source, text="Browse", command=self._browse_download_root).grid(row=2, column=4, padx=6, pady=6)

        ttk.Label(source, text="Local folder name").grid(row=3, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(source, textvariable=self.local_folder_name_var).grid(row=3, column=1, columnspan=3, sticky="ew", padx=6, pady=6)
        ttk.Button(source, text="Open local folder", command=self._open_local_folder).grid(row=3, column=4, padx=6, pady=6)

        ttk.Label(source, text="Final local path").grid(row=4, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(source, textvariable=self.local_dir_var, state="readonly").grid(row=4, column=1, columnspan=4, sticky="ew", padx=6, pady=6)
        source.grid_columnconfigure(1, weight=1)
        source.grid_columnconfigure(3, weight=1)

        options = ttk.LabelFrame(frame, text="3. Download options")
        options.pack(fill="x", pady=(0, 10))

        ttk.Label(options, text="HF token optional").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(options, textvariable=self.token_var, show="*").grid(row=0, column=1, columnspan=3, sticky="ew", padx=6, pady=6)
        ttk.Label(options, text="Endpoint optional").grid(row=1, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(options, textvariable=self.endpoint_var).grid(row=1, column=1, columnspan=3, sticky="ew", padx=6, pady=6)

        ttk.Label(options, text="Allow patterns").grid(row=2, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(options, textvariable=self.allow_patterns_var).grid(row=2, column=1, columnspan=3, sticky="ew", padx=6, pady=6)
        ttk.Label(options, text="Ignore patterns").grid(row=3, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(options, textvariable=self.ignore_patterns_var).grid(row=3, column=1, columnspan=3, sticky="ew", padx=6, pady=6)

        ttk.Label(options, text="Max workers").grid(row=4, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(options, textvariable=self.max_workers_var, width=10).grid(row=4, column=1, sticky="w", padx=6, pady=6)
        ttk.Checkbutton(options, text="Use hf_transfer acceleration", variable=self.use_hf_transfer_var, command=self._refresh_command_preview).grid(row=4, column=2, sticky="w", padx=6, pady=6)
        ttk.Checkbutton(options, text="Force re-download", variable=self.force_download_var, command=self._refresh_command_preview).grid(row=5, column=1, sticky="w", padx=6, pady=6)
        ttk.Checkbutton(options, text="Resume download", variable=self.resume_download_var, command=self._refresh_command_preview).grid(row=5, column=2, sticky="w", padx=6, pady=6)
        ttk.Checkbutton(options, text="Local files only", variable=self.local_files_only_var, command=self._refresh_command_preview).grid(row=5, column=3, sticky="w", padx=6, pady=6)
        options.grid_columnconfigure(1, weight=1)

        preview = ttk.LabelFrame(frame, text="4. Command preview")
        preview.pack(fill="x", pady=(0, 10))
        self.preview_text = tk.Text(preview, height=7, wrap="word")
        self.preview_text.pack(fill="x", padx=6, pady=6)
        self.preview_text.configure(state="disabled")

        logs = ttk.LabelFrame(frame, text="5. Log")
        logs.pack(fill="both", expand=True, pady=(0, 10))
        self.log_text = tk.Text(logs, height=14, wrap="word")
        self.log_text.pack(fill="both", expand=True, padx=6, pady=6)

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Download", command=self._download).pack(side="left", padx=(0, 6))
        ttk.Button(buttons, text="Save .bat", command=self._save_bat).pack(side="left", padx=6)
        ttk.Button(buttons, text="Save GUI Config", command=self._save_config).pack(side="right", padx=6)
        ttk.Button(buttons, text="Load GUI Config", command=self._load_config_dialog).pack(side="right", padx=6)
        ttk.Label(frame, textvariable=self.status_var, anchor="w").pack(fill="x", pady=(8, 0))

        watched_vars = [
            self.python_exe_var,
            self.repo_id_var,
            self.repo_type_var,
            self.revision_var,
            self.download_root_var,
            self.local_folder_name_var,
            self.token_var,
            self.endpoint_var,
            self.allow_patterns_var,
            self.ignore_patterns_var,
            self.max_workers_var,
        ]
        for var in watched_vars:
            var.trace_add("write", lambda *_: self._on_any_change())

    def _on_any_change(self):
        self._refresh_local_dir()
        self._refresh_command_preview()

    def _browse_python(self):
        chosen = filedialog.askopenfilename(
            title="Select Python executable",
            filetypes=[("Python executable", "python.exe"), ("Executable", "*.exe"), ("All files", "*.*")],
        )
        if chosen:
            self.python_exe_var.set(chosen)

    def _browse_download_root(self):
        chosen = filedialog.askdirectory(title="Select download root folder")
        if chosen:
            self.download_root_var.set(chosen)

    def _auto_local_name(self):
        self.local_folder_name_var.set(sanitize_repo_id(self.repo_id_var.get()))

    def _refresh_local_dir(self):
        root = self.download_root_var.get().strip()
        name = self.local_folder_name_var.get().strip()
        repo = self.repo_id_var.get().strip()
        if repo and not name:
            name = sanitize_repo_id(repo)
        if root and name:
            self.local_dir_var.set(str(Path(root) / name))
        elif root:
            self.local_dir_var.set(root)
        else:
            self.local_dir_var.set("")

    def _open_local_folder(self):
        path = Path(self.local_dir_var.get().strip())
        path.mkdir(parents=True, exist_ok=True)
        if is_windows():
            os.startfile(str(path))
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def _append_log(self, text: str):
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")

    def _poll_log_queue(self):
        try:
            while True:
                msg = self.log_queue.get_nowait()
                self._append_log(msg)
        except queue.Empty:
            pass
        self.root.after(200, self._poll_log_queue)

    def _validate(self):
        if not self.repo_id_var.get().strip():
            raise ValueError("Remote repo ID is required, for example: Qwen/Qwen3-Embedding-8B-GGUF")
        if not self.download_root_var.get().strip():
            raise ValueError("Download root folder is required.")
        if not self.local_dir_var.get().strip():
            raise ValueError("Final local path is empty.")
        try:
            workers = int(self.max_workers_var.get().strip() or "8")
            if workers < 1:
                raise ValueError
        except ValueError:
            raise ValueError("Max workers must be a positive integer.")

    def _snapshot_kwargs(self) -> Dict[str, object]:
        self._validate()
        kwargs: Dict[str, object] = {
            "repo_id": self.repo_id_var.get().strip(),
            "repo_type": self.repo_type_var.get().strip() or "model",
            "local_dir": self.local_dir_var.get().strip(),
            "revision": self.revision_var.get().strip() or None,
            "allow_patterns": split_patterns(self.allow_patterns_var.get()),
            "ignore_patterns": split_patterns(self.ignore_patterns_var.get()),
            "max_workers": int(self.max_workers_var.get().strip() or "8"),
            "force_download": bool(self.force_download_var.get()),
            "local_files_only": bool(self.local_files_only_var.get()),
        }
        token = self.token_var.get().strip()
        if token:
            kwargs["token"] = token
        endpoint = self.endpoint_var.get().strip()
        if endpoint:
            kwargs["endpoint"] = endpoint
        # resume_download is deprecated in newer huggingface_hub versions, so do not pass it.
        # Modern snapshot_download resumes by default when possible.
        return kwargs

    def _build_python_one_liner(self) -> str:
        kwargs = self._snapshot_kwargs().copy()
        safe_kwargs = kwargs.copy()
        if safe_kwargs.get("token"):
            safe_kwargs["token"] = "***MASKED***"
        code = (
            "from huggingface_hub import snapshot_download; "
            f"kwargs={repr(kwargs)}; "
            "path=snapshot_download(**kwargs); "
            "print('Downloaded to:', path)"
        )
        masked_code = (
            "from huggingface_hub import snapshot_download; "
            f"kwargs={repr(safe_kwargs)}; "
            "path=snapshot_download(**kwargs); "
            "print('Downloaded to:', path)"
        )
        return code, masked_code

    def _build_bat_content(self) -> str:
        self._validate()
        python_exe = self.python_exe_var.get().strip() or "python"
        code, masked_code = self._build_python_one_liner()
        env_lines = []
        if self.use_hf_transfer_var.get():
            env_lines.append("set HF_HUB_ENABLE_HF_TRANSFER=1")
        if self.endpoint_var.get().strip():
            env_lines.append(f"set HF_ENDPOINT={self.endpoint_var.get().strip()}")

        content_lines = [
            "@echo off",
            "chcp 65001 >nul",
            "setlocal EnableExtensions",
            "title Hugging Face Model Downloader",
            "echo ============================================================",
            "echo Hugging Face Model Downloader",
            "echo ============================================================",
            f"echo Repo ID: {self.repo_id_var.get().strip()}",
            f"echo Local path: {self.local_dir_var.get().strip()}",
            f"echo Token: {mask_token(self.token_var.get())}",
        ]
        content_lines.extend(env_lines)
        content_lines.extend([
            "echo.",
            f"echo {masked_code}",
            f"{quote_arg(python_exe)} -c {quote_arg(code)}",
            "if errorlevel 1 (",
            "  echo.",
            "  echo Download failed with errorlevel %ERRORLEVEL%",
            "  pause",
            "  exit /b %ERRORLEVEL%",
            ")",
            "echo.",
            "echo Download completed.",
            "pause",
            "endlocal",
        ])
        return "\n".join(content_lines) + "\n"

    def _refresh_command_preview(self):
        try:
            content = self._build_bat_content()
            if self.token_var.get().strip():
                content = content.replace(self.token_var.get().strip(), "***MASKED***")
        except Exception as exc:
            content = f"<incomplete> {exc}"
        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("1.0", content)
        self.preview_text.configure(state="disabled")

    def _check_dependency(self):
        python_exe = self.python_exe_var.get().strip() or "python"
        cmd = [python_exe, "-c", "import huggingface_hub; print(huggingface_hub.__version__)"]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                messagebox.showinfo("Dependency OK", f"huggingface_hub version: {result.stdout.strip()}")
            else:
                messagebox.showerror("Dependency missing", result.stderr.strip() or result.stdout.strip())
        except Exception as exc:
            messagebox.showerror("Check failed", str(exc))

    def _install_dependency(self):
        python_exe = self.python_exe_var.get().strip() or "python"
        content = (
            "@echo off\n"
            "chcp 65001 >nul\n"
            "title Install Hugging Face downloader dependencies\n"
            "echo Installing huggingface_hub and hf_transfer...\n"
            f"{quote_arg(python_exe)} -m pip install --upgrade pip\n"
            f"{quote_arg(python_exe)} -m pip install --upgrade huggingface_hub hf_transfer\n"
            "echo.\n"
            "echo Done.\n"
            "pause\n"
        )
        path = filedialog.asksaveasfilename(
            title="Save dependency installer batch file",
            defaultextension=".bat",
            initialfile="install_hf_downloader_dependencies.bat",
            filetypes=[("Batch file", "*.bat"), ("All files", "*.*")],
        )
        if not path:
            return
        Path(path).write_text(content, encoding="utf-8")
        self.status_var.set(f"Saved dependency installer: {path}")
        if messagebox.askyesno("Run now?", "Dependency installer .bat saved. Run it now?"):
            subprocess.Popen(["cmd.exe", "/k", path], creationflags=subprocess.CREATE_NEW_CONSOLE)

    def _download_worker(self, kwargs: Dict[str, object]):
        try:
            if self.use_hf_transfer_var.get():
                os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
            endpoint = self.endpoint_var.get().strip()
            if endpoint:
                os.environ["HF_ENDPOINT"] = endpoint

            self.log_queue.put("Importing huggingface_hub...")
            from huggingface_hub import snapshot_download

            safe_kwargs = kwargs.copy()
            if safe_kwargs.get("token"):
                safe_kwargs["token"] = mask_token(str(safe_kwargs["token"]))
            self.log_queue.put("Starting download with settings:")
            self.log_queue.put(json.dumps(safe_kwargs, indent=2, ensure_ascii=False))

            path = snapshot_download(**kwargs)
            self.log_queue.put(f"Download completed: {path}")
            self.status_var.set(f"Download completed: {path}")
            self._save_config(silent=True)
        except Exception as exc:
            self.log_queue.put(f"ERROR: {exc}")
            self.status_var.set("Download failed")
        finally:
            self.worker_thread = None

    def _download(self):
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("Already running", "A download task is already running.")
            return
        try:
            kwargs = self._snapshot_kwargs()
            Path(str(kwargs["local_dir"])).mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            messagebox.showerror("Cannot download", str(exc))
            return
        self.log_text.delete("1.0", "end")
        self.status_var.set("Downloading...")
        self.worker_thread = threading.Thread(target=self._download_worker, args=(kwargs,), daemon=True)
        self.worker_thread.start()

    def _save_bat(self):
        try:
            content = self._build_bat_content()
        except Exception as exc:
            messagebox.showerror("Cannot save .bat", str(exc))
            return
        path = filedialog.asksaveasfilename(
            title="Save downloader batch file",
            defaultextension=".bat",
            initialfile="download_hf_model.bat",
            filetypes=[("Batch file", "*.bat"), ("All files", "*.*")],
        )
        if not path:
            return
        Path(path).write_text(content, encoding="utf-8")
        self.status_var.set(f"Saved batch file: {path}")
        self._save_config(silent=True)

    def _collect_config(self) -> Dict[str, object]:
        return {
            "python_exe": self.python_exe_var.get(),
            "repo_id": self.repo_id_var.get(),
            "repo_type": self.repo_type_var.get(),
            "revision": self.revision_var.get(),
            "download_root": self.download_root_var.get(),
            "local_folder_name": self.local_folder_name_var.get(),
            "endpoint": self.endpoint_var.get(),
            "allow_patterns": self.allow_patterns_var.get(),
            "ignore_patterns": self.ignore_patterns_var.get(),
            "max_workers": self.max_workers_var.get(),
            "use_hf_transfer": self.use_hf_transfer_var.get(),
            "force_download": self.force_download_var.get(),
            "resume_download": self.resume_download_var.get(),
            "local_files_only": self.local_files_only_var.get(),
        }

    def _apply_config(self, data: Dict[str, object]):
        if not isinstance(data, dict):
            return
        self.python_exe_var.set(str(data.get("python_exe", sys.executable or "python")))
        self.repo_id_var.set(str(data.get("repo_id", "")))
        self.repo_type_var.set(str(data.get("repo_type", "model")))
        self.revision_var.set(str(data.get("revision", "main")))
        self.download_root_var.set(str(data.get("download_root", str(Path.home() / "Downloads" / "hf-models"))))
        self.local_folder_name_var.set(str(data.get("local_folder_name", "")))
        self.endpoint_var.set(str(data.get("endpoint", "")))
        self.allow_patterns_var.set(str(data.get("allow_patterns", "")))
        self.ignore_patterns_var.set(str(data.get("ignore_patterns", "*.msgpack, *.h5, *.ot, *.onnx")))
        self.max_workers_var.set(str(data.get("max_workers", "8")))
        self.use_hf_transfer_var.set(bool(data.get("use_hf_transfer", True)))
        self.force_download_var.set(bool(data.get("force_download", False)))
        self.resume_download_var.set(bool(data.get("resume_download", True)))
        self.local_files_only_var.set(bool(data.get("local_files_only", False)))
        self._refresh_local_dir()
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
                self._apply_config(json.loads(path.read_text(encoding="utf-8")))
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
            self._apply_config(json.loads(Path(path).read_text(encoding="utf-8")))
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
    HFDownloaderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
