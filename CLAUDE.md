# Chatterbox TTS

Text-to-speech and voice conversion library by Resemble AI.

## Project Structure

- `src/chatterbox/` - Main source code
  - `tts.py` - Standard ChatterboxTTS model
  - `tts_turbo.py` - Turbo (faster) model variant
  - `vc.py` - Voice conversion
  - `mtl_tts.py` - Multilingual TTS
  - `models/` - Model implementations (T3, S3Gen, tokenizers, etc.)

## Local Modifications

The following files have been modified from upstream for aarch64/Jetson compatibility:

### pyproject.toml
- `numpy>=1.24.0` (removed `<1.26.0` upper bound)
- `torch>=2.6.0` (changed from `==2.6.0`)
- `torchaudio>=2.6.0` (changed from `==2.6.0`)

### src/chatterbox/tts_turbo.py
- Line 197: Changed `token=os.getenv("HF_TOKEN") or True` to `token=os.getenv("HF_TOKEN") or None`

### GB10 GPU patches (compute capability 12.1)
FFT operations patched to run on CPU to avoid CUDA JIT compilation failures:
- `src/chatterbox/models/s3gen/xvector.py` - Kaldi.fbank on CPU
- `src/chatterbox/models/s3tokenizer/s3tokenizer.py` - torch.stft on CPU
- `src/chatterbox/models/voice_encoder/voice_encoder.py` - float32 dtype fix

## Installation

See KNOTES.md for detailed installation steps on aarch64/Jetson systems.

Quick version:
```bash
source chatterboxenv/bin/activate
pip install torch==2.9.1 torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

## Running

```bash
source chatterboxenv/bin/activate
python3 kturbo.py
```

## Key APIs

### ChatterboxTurboTTS
```python
from chatterbox.tts_turbo import ChatterboxTurboTTS

model = ChatterboxTurboTTS.from_pretrained(device="cuda")
wav = model.generate(text, audio_prompt_path="optional_voice_ref.wav")
# wav is torch tensor [1, samples] at model.sr (24000 Hz)
```

### ChatterboxTTS (standard model)
```python
from chatterbox.tts import ChatterboxTTS

model = ChatterboxTTS.from_pretrained(device="cuda")
wav = model.generate(text, audio_prompt_path="voice_ref.wav")
```

## Notes

- Models are downloaded from HuggingFace Hub (public, no auth needed)
- Use `soundfile` for saving WAV files on aarch64 (torchcodec unavailable)
- Sample rate is 24000 Hz
