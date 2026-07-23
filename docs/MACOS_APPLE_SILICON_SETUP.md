# Gwen-TTS on macOS Apple Silicon

This repository is configured for local Vietnamese voice cloning on Apple Silicon Macs (tested on an M1, macOS 26.5.1).

## What differs from the upstream CUDA instructions

The upstream quick-start targets NVIDIA CUDA 12.4 and `flash-attn`. Those are not available on macOS:

- macOS installs the native PyPI ARM builds of PyTorch and Torchaudio rather than CUDA wheels.
- `flash-attn` is intentionally omitted; the program uses PyTorch SDPA attention instead.
- Apple MPS/Metal is **supported** and is the default device on Apple Silicon. Two macOS-specific issues are handled in `inference.py`:
  1. torch 2.6's MPS backend aborts when transformers passes `enable_gqa=True` to SDPA (grouped-query KV heads are never expanded, producing an `mps_matmul` shape error). The script patches `use_gqa_in_sdpa` to force the `repeat_kv` path on MPS.
  2. float16 overflows to NaN in this model's logits (`probability tensor contains inf/nan`), so MPS runs in bfloat16, matching the training dtype.

Note: on an M1, MPS and CPU generate at roughly the same speed (~0.13x realtime) — this small autoregressive model is not matmul-bound. Newer chips (M3/M4) benefit more from MPS. Both are slower than an NVIDIA CUDA GPU.

## Prerequisites

```bash
# Install Homebrew if needed: https://brew.sh
brew install sox

# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal after installing `uv`, or ensure its install directory is on `PATH`.

## Install

```bash
git clone https://github.com/viethoang88/gwen-tts.git
cd gwen-tts
git checkout macos-local-tts
uv sync --python 3.11
```

The first generation automatically downloads the `g-group-ai-lab/gwen-tts-0.6B` model to Hugging Face's cache (approximately 2.3 GB in this tested installation).

## Verify the installation

```bash
uv run python inference.py --list_speakers
uv run python inference.py \
  --text "Xin chào, đây là kiểm tra cài đặt Gwen TTS." \
  --speaker yen_nhi \
  --output output-smoke.wav
```

Expected result: the command reports a saved 24 kHz WAV file. The script defaults to MPS on Apple Silicon; pass `--device cpu` to force CPU.

## Use a bundled reference voice

```bash
uv run python inference.py \
  --text "Xin chào, tôi là Bé Kẹp." \
  --speaker yen_nhi \
  --output be-kep.wav
```

List included speakers with:

```bash
uv run python inference.py --list_speakers
```

## Clone a custom voice

Use a clean, short reference WAV and provide an accurate Vietnamese transcript of that reference audio.

```bash
uv run python inference.py \
  --text "Nội dung bạn muốn đọc." \
  --ref_audio /absolute/path/to/reference.wav \
  --ref_text "Bản chép lời chính xác của audio tham chiếu." \
  --output cloned.wav
```

## Troubleshooting

### `sox: command not found`

```bash
brew install sox
```

### It tries to install CUDA wheels on macOS

Use the `macos-local-tts` branch from the fork above. It limits the CUDA wheel index to Linux x86_64 and installs native macOS PyTorch instead.

### MPS/Metal crashes with an `mps_matmul` shape error

This should no longer happen — `inference.py` patches transformers' `use_gqa_in_sdpa` on MPS (torch 2.6's MPS SDPA cannot handle `enable_gqa=True`). If you still hit it, make sure you are running through `inference.py` (the patch is applied in `load_model`), or fall back to CPU:

```bash
uv run python inference.py --text "Xin chào." --speaker yen_nhi --device cpu
```

### `probability tensor contains inf/nan` on MPS

Caused by running the model in float16. `inference.py` uses bfloat16 on MPS by default; if you pass a custom dtype, keep it at bfloat16 or float32.

### `flash-attn` warning

Expected on macOS. It is a CUDA-oriented optimization; the code falls back to SDPA automatically.

## Tested configuration

- Apple M1 / macOS 26.5.1
- Python 3.11.14 via `uv`
- PyTorch 2.6.0 / Torchaudio 2.6.0
- qwen-tts 0.1.1
- SoX 14.4.2
- Vietnamese smoke generation: passed on both MPS (default) and CPU, producing valid 24 kHz PCM WAVs
