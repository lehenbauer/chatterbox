# Chatterbox Installation Notes (NVIDIA Jetson / aarch64)

## Prerequisites

- Python 3.12
- NVIDIA GPU with CUDA support
- CUDA 12.8 compatible system

## Installation Steps

### 1. Create and activate virtual environment

```bash
python3 -m venv chatterboxenv
source chatterboxenv/bin/activate
```

### 2. Install PyTorch with CUDA support FIRST

The default pip install pulls CPU-only torch for aarch64. Install CUDA-enabled torch before installing chatterbox:

```bash
pip install torch==2.9.1 torchaudio --index-url https://download.pytorch.org/whl/cu128
```

### 3. Install chatterbox

```bash
pip install -e .
```

Note: The pyproject.toml has been modified to:
- Allow `numpy>=1.24.0` (removed upper bound - old numpy doesn't build on Python 3.12)
- Allow `torch>=2.6.0` and `torchaudio>=2.6.0` (to permit CUDA-enabled 2.9.x versions)

### 4. Code modifications

**src/chatterbox/tts_turbo.py:197** - Changed HuggingFace token handling:
```python
# Before: token=os.getenv("HF_TOKEN") or True
# After:
token=os.getenv("HF_TOKEN") or None
```
The model is public, so no authentication is required.

## Additional Patches for GB10 / Compute Capability 12.1

The NVIDIA GB10 (compute capability 12.1) is newer than PyTorch 2.9.1 supports. FFT operations trigger CUDA JIT compilation which fails with `nvrtc: error: invalid value for --gpu-architecture`.

The following files were patched to run FFT/spectral operations on CPU:

### src/chatterbox/models/s3gen/xvector.py
Run `Kaldi.fbank` on CPU to avoid JIT compilation:
```python
# In extract_feature():
orig_device = au.device
au_cpu = au.cpu()
feature = Kaldi.fbank(au_cpu.unsqueeze(0), num_mel_bins=80)
feature = feature.to(orig_device)
```

### src/chatterbox/models/s3tokenizer/s3tokenizer.py
Run `torch.stft` on CPU:
```python
# In log_mel_spectrogram():
audio_cpu = audio.cpu()
# ... stft on CPU ...
magnitudes = magnitudes.to(device=self.device, dtype=torch.float32)
```

### src/chatterbox/models/voice_encoder/voice_encoder.py
Ensure float32 dtype:
```python
# In embeds_from_mels():
mels.to(device=self.device, dtype=torch.float32)
```

## Usage Notes

### Saving audio files

`torchaudio.save()` in version 2.9.x requires `torchcodec`, which isn't available for aarch64. Use `soundfile` instead:

```python
import soundfile as sf
from chatterbox.tts_turbo import ChatterboxTurboTTS

model = ChatterboxTurboTTS.from_pretrained(device="cuda")
wav = model.generate("Your text here")

# Save with soundfile instead of torchaudio
sf.write("output.wav", wav.squeeze().numpy(), model.sr)
```

### GPU Compatibility Warning

You may see this warning:
```
Found GPU0 NVIDIA GB10 which is of cuda capability 12.1.
Minimum and Maximum cuda capability supported by this version of PyTorch is (8.0) - (12.0)
```

This can be ignored - it still works on the GB10.
