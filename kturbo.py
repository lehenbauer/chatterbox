#!/usr/bin/env python3
"""
Chatterbox TTS CLI

Usage:
    # Text from command line, output to file
    python kturbo.py -t "Hello world" -o hello.wav

    # Text from stdin, pipe to audio player
    echo "Hello world" | python kturbo.py | aplay -f S16_LE -r 24000 -c 1

    # Text from file, clone voice from audio prompt
    python kturbo.py -f input.txt -p voice_sample.wav -o output.wav

    # Use standard model (higher quality, supports exaggeration)
    python kturbo.py -m standard -t "Hello" -p voice.wav -e 0.7 -o output.wav

    # Interactive: type text, press Ctrl+D
    python kturbo.py -o output.wav
"""

import argparse
import sys
import io
import os
from contextlib import contextmanager
import soundfile as sf


@contextmanager
def redirect_stdout_to_stderr():
    """Redirect stdout to stderr temporarily (for noisy libraries)."""
    old_stdout = sys.stdout
    sys.stdout = sys.stderr
    # Also redirect at file descriptor level for C libraries
    stdout_fd = sys.stdout.fileno()
    stderr_fd = sys.stderr.fileno()
    old_stdout_fd = os.dup(1)
    os.dup2(stderr_fd, 1)
    try:
        yield
    finally:
        sys.stdout = old_stdout
        os.dup2(old_stdout_fd, 1)
        os.close(old_stdout_fd)


def main():
    parser = argparse.ArgumentParser(
        description="Chatterbox Text-to-Speech",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Model selection
    parser.add_argument(
        "-m", "--model",
        choices=["turbo", "standard"],
        default="turbo",
        help="Model: turbo (fast) or standard (higher quality, supports exaggeration/cfg). Default: turbo"
    )

    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "-t", "--text",
        help="Text to synthesize (if not specified, reads from stdin)"
    )
    input_group.add_argument(
        "-f", "--file",
        help="Read text from file"
    )

    # Audio prompt for voice cloning
    parser.add_argument(
        "-p", "--prompt",
        help="Audio file (10+ seconds) to clone voice from"
    )

    # Generation parameters
    parser.add_argument(
        "-e", "--exaggeration",
        type=float,
        default=0.5,
        help="Voice exaggeration 0.0-1.0 (default: 0.5, standard model only)"
    )
    parser.add_argument(
        "--cfg",
        type=float,
        default=0.5,
        help="Classifier-free guidance weight (default: 0.5, standard model only)"
    )

    # Output options
    parser.add_argument(
        "-o", "--output",
        help="Output WAV file (use '-' for stdout). Required if stdout is a terminal."
    )

    # Device selection
    parser.add_argument(
        "-d", "--device",
        default="cuda",
        help="Device to run on (default: cuda)"
    )

    args = parser.parse_args()

    # Determine if we're writing to stdout
    write_to_stdout = False
    if args.output == "-":
        write_to_stdout = True
    elif args.output is None:
        if sys.stdout.isatty():
            parser.error("stdout is a terminal. Specify -o FILE or pipe output (e.g., | aplay ...)")
        write_to_stdout = True

    # Get input text
    if args.text:
        text = args.text
    elif args.file:
        with open(args.file, "r") as f:
            text = f.read().strip()
    else:
        # Read from stdin
        if sys.stdin.isatty():
            print("Enter text (Ctrl+D to finish):", file=sys.stderr)
        text = sys.stdin.read().strip()

    if not text:
        parser.error("No text provided")

    # Load model and generate (redirect library stdout to stderr)
    with redirect_stdout_to_stderr():
        if args.model == "turbo":
            from chatterbox.tts_turbo import ChatterboxTurboTTS
            print(f"Loading Turbo model on {args.device}...", file=sys.stderr)
            model = ChatterboxTurboTTS.from_pretrained(device=args.device)
        else:
            from chatterbox.tts import ChatterboxTTS
            print(f"Loading Standard model on {args.device}...", file=sys.stderr)
            model = ChatterboxTTS.from_pretrained(device=args.device)

        # Generate audio
        print(f"Generating speech for: {text[:50]}{'...' if len(text) > 50 else ''}", file=sys.stderr)

        if args.model == "turbo":
            if args.prompt:
                wav = model.generate(text, audio_prompt_path=args.prompt)
            else:
                wav = model.generate(text)
        else:
            # Standard model supports exaggeration and cfg
            if args.prompt:
                wav = model.generate(
                    text,
                    audio_prompt_path=args.prompt,
                    exaggeration=args.exaggeration,
                    cfg_weight=args.cfg
                )
            else:
                wav = model.generate(
                    text,
                    exaggeration=args.exaggeration,
                    cfg_weight=args.cfg
                )

    # Convert to numpy
    audio_data = wav.squeeze().numpy()

    # Write output
    if write_to_stdout:
        # Write WAV to stdout
        buf = io.BytesIO()
        sf.write(buf, audio_data, model.sr, format="WAV", subtype="PCM_16")
        sys.stdout.buffer.write(buf.getvalue())
    else:
        sf.write(args.output, audio_data, model.sr)
        print(f"Wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
