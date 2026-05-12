# llama.cpp GUI Toolkit

A lightweight Windows-focused GUI toolkit for common `llama.cpp` workflows:

1. Launching `llama-server.exe` with configurable runtime parameters.
2. Converting Hugging Face models to GGUF.
3. Downloading Hugging Face models by repo ID.

The project is intentionally built with Python Tkinter so the core GUI can run without a heavy framework such as Qt.

---

## Included tools

| File | Purpose |
|---|---|
| `llama_cpp_gui_launcher.py` | GUI launcher for `llama-server.exe`, `llama-cli.exe`, and other llama.cpp binaries. Generates runnable `.bat` files and can launch the process directly. |
| `llama_cpp_gguf_converter_gui.py` | GUI for converting Hugging Face model folders or remote repo IDs into GGUF using `convert_hf_to_gguf.py`, with optional post-conversion quantization using `llama-quantize.exe`. |
| `hf_model_downloader_gui.py` | GUI for downloading Hugging Face models by remote repo ID to a selected local folder. Supports token, revision, include/exclude patterns, and `hf_transfer` acceleration. |

---

## Recommended folder structure

Example:

```text
F:\model\Llama cpp gui\
├── .venv\
├── llama_cpp_gui_launcher.py
├── llama_cpp_gguf_converter_gui.py
├── hf_model_downloader_gui.py
└── README.md

F:\model\llama-b913-bin-win-cuda-13.1-x64\
├── llama-server.exe
├── llama-cli.exe
├── llama-quantize.exe
└── ...

F:\model\llama.cpp-source\
├── convert_hf_to_gguf.py
├── requirements.txt
└── ...
```

Important distinction:

- The llama.cpp **binary release folder** normally contains `.exe` files such as `llama-server.exe` and `llama-quantize.exe`.
- The llama.cpp **source folder** contains Python conversion scripts such as `convert_hf_to_gguf.py` and `requirements.txt`.

For the GGUF converter GUI, it is normal to use:

```text
Convert script: llama.cpp source folder\convert_hf_to_gguf.py
Quantize exe  : llama.cpp binary folder\llama-quantize.exe
```

---

## Requirements

### Base GUI requirements

- Windows 10 or Windows 11
- Python 3.10 or newer, Python 3.11 recommended
- Tkinter, usually included with official Windows Python builds

The launcher GUI itself only uses the Python standard library.

### Extra requirements for Hugging Face download GUI

```powershell
pip install --upgrade huggingface_hub hf_transfer
```

### Extra requirements for GGUF conversion

Install llama.cpp conversion dependencies from the llama.cpp source folder:

```powershell
python -m pip install --upgrade pip
python -m pip install -r "F:\model\llama.cpp-source\requirements.txt"
```

If you only need Hugging Face to GGUF conversion, this may also be enough:

```powershell
python -m pip install -r "F:\model\llama.cpp-source\requirements-convert_hf_to_gguf.txt"
```

---

## Setup

Create and activate a virtual environment:

```powershell
cd "F:\model\Llama cpp gui"
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python --version
```

Install optional downloader dependencies:

```powershell
pip install --upgrade huggingface_hub hf_transfer
```

Install optional llama.cpp converter dependencies:

```powershell
pip install -r "F:\model\llama.cpp-source\requirements.txt"
```

---

## Usage

### 1. llama.cpp launcher GUI

Run:

```powershell
cd "F:\model\Llama cpp gui"
.\.venv\Scripts\Activate.ps1
python .\llama_cpp_gui_launcher.py
```

Typical workflow:

1. Select the llama.cpp binary folder.
2. Click `Rescan EXEs`.
3. Select `llama-server.exe`.
4. Choose model path and runtime parameters.
5. Click `Save .bat` to generate a reusable launcher script, or click `Run` to start directly.

Common parameters exposed by the GUI include:

- `--model`
- `--host`
- `--port`
- `--ctx-size`
- `--n-gpu-layers`
- `--device`
- `--split-mode`
- `--tensor-split`
- `--flash-attn`
- `--cache-type-k`
- `--cache-type-v`
- `--kv-offload` / `--no-kv-offload`
- `--cont-batching`
- `--cache-prompt`
- `--jinja`
- `--reasoning`
- `--mmproj`

---

### 2. GGUF converter GUI

Run:

```powershell
cd "F:\model\Llama cpp gui"
.\.venv\Scripts\Activate.ps1
python .\llama_cpp_gguf_converter_gui.py
```

Typical workflow:

1. Select the llama.cpp source folder.
2. Click `Rescan` to locate `convert_hf_to_gguf.py`.
3. Select Python from this project’s `.venv`.
4. Select `llama-quantize.exe` from the llama.cpp binary folder.
5. Select a local Hugging Face model folder, or enter a Hugging Face repo ID and enable remote mode.
6. Select the target GGUF folder.
7. Choose conversion output type, usually `f16` or `bf16`.
8. Optionally enable post-conversion quantization and choose `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, etc.
9. Click `Save .bat` or `Run`.

Recommended basic flow:

```text
Hugging Face model folder
        ↓
convert_hf_to_gguf.py
        ↓
f16 / bf16 GGUF
        ↓
llama-quantize.exe
        ↓
Q4_K_M / Q5_K_M / Q6_K / Q8_0 GGUF
```

---

### 3. Hugging Face model downloader GUI

Run:

```powershell
cd "F:\model\Llama cpp gui"
.\.venv\Scripts\Activate.ps1
python .\hf_model_downloader_gui.py
```

Typical workflow:

1. Enter the Hugging Face repo ID, for example:

   ```text
   Qwen/Qwen3-Embedding-8B-GGUF
   ```

2. Select the local download root folder.
3. Click `Auto local name`.
4. Optionally enter an HF token for private or gated models.
5. Optionally set `Allow patterns`, for example:

   ```text
   *.gguf
   ```

6. Click `Download`.

The final local path is shown in the GUI before downloading.

---

## Useful patterns

### Download only GGUF files

Set `Allow patterns` to:

```text
*.gguf
```

### Ignore unnecessary framework files

Set `Ignore patterns` to:

```text
*.msgpack, *.h5, *.ot, *.onnx
```

### Use Hugging Face acceleration

Enable:

```text
Use hf_transfer acceleration
```

This sets:

```powershell
$env:HF_HUB_ENABLE_HF_TRANSFER="1"
```

---

## Packaging to EXE

Install PyInstaller:

```powershell
pip install pyinstaller
```

Build each GUI:

```powershell
pyinstaller --onefile --noconsole .\llama_cpp_gui_launcher.py
pyinstaller --onefile --noconsole .\llama_cpp_gguf_converter_gui.py
pyinstaller --onefile --noconsole .\hf_model_downloader_gui.py
```

Output files will be under:

```text
dist\
```

For troubleshooting, remove `--noconsole` so Python errors remain visible:

```powershell
pyinstaller --onefile .\llama_cpp_gui_launcher.py
```

---

## Troubleshooting

### `Convert script not found`

You likely selected a llama.cpp binary release folder instead of a source folder.

Fix:

1. Clone llama.cpp source:

   ```powershell
   cd "F:\model"
   git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-source
   ```

2. In the converter GUI, set:

   ```text
   llama.cpp folder: F:\model\llama.cpp-source
   Convert script  : F:\model\llama.cpp-source\convert_hf_to_gguf.py
   Quantize exe    : F:\model\llama-b913-bin-win-cuda-13.1-x64\llama-quantize.exe
   ```

### Hugging Face repo ID is not a local folder

If the source model field contains a remote repo ID such as:

```text
HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive
```

then enable:

```text
Remote HF repo ID mode
```

Otherwise, download the model first with `hf_model_downloader_gui.py` and then select the downloaded local folder.

### Private or gated model cannot download

Create a Hugging Face access token and paste it into the `HF token` field of the downloader GUI.

Do not commit tokens to GitHub.

### PowerShell cannot activate `.venv`

Run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

---

## GitHub upload quick start

Recommended repository name:

```text
llama-cpp-gui-toolkit
```

Initialize and push with GitHub CLI:

```powershell
cd "F:\model\Llama cpp gui"

git init

git add llama_cpp_gui_launcher.py llama_cpp_gguf_converter_gui.py hf_model_downloader_gui.py README.md .gitignore

git commit -m "Initial commit: llama.cpp GUI toolkit"

gh auth login

gh repo create llama-cpp-gui-toolkit --public --source . --remote origin --push
```

Alternative manual remote method:

```powershell
cd "F:\model\Llama cpp gui"

git init
git add .
git commit -m "Initial commit: llama.cpp GUI toolkit"

git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/llama-cpp-gui-toolkit.git
git push -u origin main
```


