# ThoughtCapture v0.1

A local-first voice note application for Windows. Press Enter, speak, press Enter
again: ThoughtCapture records your microphone, transcribes the recording locally
with **faster-whisper Small (CPU, INT8)**, formats it into Markdown with your
local **Ollama `gemma3:1b`** model, and saves a timestamped note under
`%LOCALAPPDATA%\ThoughtCapture\notes`.

Everything stays on your machine. There is no GUI, database, authentication,
cloud service, external inference API or telemetry in v0.1.

## How it works

1. **Record** - `sounddevice` captures 16 kHz mono float32 audio from the default
   input device into memory while you press Enter to start and stop.
2. **Transcribe** - the audio is written to a short-lived WAV in the system temp
   directory, decoded to a float32 array, and transcribed by faster-whisper
   (`small`, `cpu`, `int8`).
3. **Delete audio** - the temporary WAV is removed in a `finally` block as soon
   as transcription ends, whether it succeeded or failed.
4. **Preserve** - the raw transcript is saved as a complete Markdown note
   **before** Ollama is contacted.
5. **Format** - the transcript is sent to the local Ollama REST API
   (`POST http://127.0.0.1:11434/api/generate`, model `gemma3:1b`). On success
   the note is atomically replaced with the formatted note, followed by an
   `## Original transcript` section. On any Ollama failure (not running, model
   missing, timeout, HTTP error, empty/invalid response) the original transcript
   is kept and the error is recorded in the note's frontmatter.
6. **Report** - transcription and formatting latency are printed separately and
   stored in the note frontmatter.

## Requirements

- Windows 11 and Python 3.12
- A working microphone (the default input device is used)
- [Ollama](https://ollama.com/) installed and running locally with `gemma3:1b`
  (`ollama pull gemma3:1b`)
- Internet access **on the first transcription only**, so faster-whisper can
  download the `small` model (about 460 MB) into the Hugging Face cache

## Setup

```powershell
cd "C:\DEV WORK\Thought-Capture"
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull gemma3:1b
ollama list   # should include gemma3:1b
```

Ollama normally runs as a background app after installation. If it is not
running, start it with `ollama serve`.

For development and tests:

```powershell
python -m pip install -r requirements-dev.txt
```

Current environment used for development: Python 3.12.10, faster-whisper 1.2.1,
sounddevice 0.5.6, NumPy 2.6.0, requests 2.34.2, Ollama 0.40.26, `gemma3:1b`.

## Usage

```powershell
python -m thoughtcapture
```

```text
ThoughtCapture v0.1 - local-first voice notes
Notes folder: C:\Users\<you>\AppData\Local\ThoughtCapture\notes
Press Enter to start recording (Ctrl+C to quit)...
Recording... Press Enter to stop.

Transcribing with faster-whisper small on CPU (INT8)...
Original transcript saved to C:\Users\<you>\AppData\Local\ThoughtCapture\notes\2026-12-30_140510.md
Formatting with Ollama (gemma3:1b)...
Transcription: 4.70 s
Formatting:    0.56 s (Ollama gemma3:1b)
Saved formatted note with the original transcript preserved.
Note: C:\Users\<you>\AppData\Local\ThoughtCapture\notes\2026-12-30_140510.md
```

If Ollama is unavailable:

```text
Transcription: 4.70 s
Formatting:    failed after 0.01 s - Ollama is not reachable at http://127.0.0.1:11434. Start it with `ollama serve` and try again.
Saved the original transcript instead (Ollama formatting unavailable).
Note: C:\Users\<you>\AppData\Local\ThoughtCapture\notes\2026-12-30_140510.md
```

### Options

| Option | Description |
| --- | --- |
| `--once` | Record and save one note, then exit. |
| `--language CODE` | Spoken language for Whisper, e.g. `en`. Default: auto-detect. |
| `--notes-dir PATH` | Save notes somewhere other than `%LOCALAPPDATA%\ThoughtCapture\notes`. |
| `--version` | Print the version and exit. |

### Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `THOUGHTCAPTURE_OLLAMA_URL` | `http://127.0.0.1:11434` | Base URL of the local Ollama server. |
| `THOUGHTCAPTURE_OLLAMA_MODEL` | `gemma3:1b` | Ollama model used for formatting. |

## Note format

Notes are UTF-8 Markdown named `YYYY-MM-DD_HHMMSS.md` from the local time of the
recording (`-2`, `-3`, ... is appended if a file with that name already exists).

Formatted note:

```markdown
---
title: "Thought Capture 2026-12-30 14:05:10"
created: 2026-12-30T14:05:10+05:30
duration_seconds: 5.78
transcription_seconds: 4.70
formatting_seconds: 0.56
formatted: true
formatting_model: "gemma3:1b"
format_error: null
---

# Test of Thought Capture

- Buy milk.
- Call the dentist tomorrow at 10:00 AM.

## Original transcript

This is a test of thought capture. Buy milk and call the dentist tomorrow at 10.
```

Fallback note when Ollama fails:

```markdown
---
title: "Thought Capture 2026-12-30 14:05:10"
created: 2026-12-30T14:05:10+05:30
duration_seconds: 5.78
transcription_seconds: 4.70
formatting_seconds: 2.04
formatted: false
formatting_model: "gemma3:1b"
format_error: "Ollama is not reachable at http://127.0.0.1:11434. Start it with `ollama serve` and try again."
---

# Original transcript

This is a test of thought capture. Buy milk and call the dentist tomorrow at 10.
```

Latency fields:

- `transcription_seconds` - WAV decoding, faster-whisper transcription and
  consuming its lazy segment generator. It **excludes** the one-time model load
  (and first-run download).
- `formatting_seconds` - wall-clock time of the Ollama request, including failed
  attempts (so a fallback note shows how long the failed attempt took).

## Privacy

- **Local inference only.** Transcription runs in-process on your CPU; formatting
  talks only to the Ollama URL above (localhost by default). The Ollama HTTP
  session explicitly disables environment proxies (`HTTP_PROXY`, `HTTPS_PROXY`,
  `ALL_PROXY`, `.netrc`) so transcripts cannot be routed through a system proxy
  by accident.
- **No telemetry.** No analytics, crash reporting, update checks or external
  inference calls.
- **Only network use:** the first-run faster-whisper model download from Hugging
  Face (standard `huggingface_hub` cache) and requests to your Ollama server.
- **Temporary audio is deleted.** Recordings are held in RAM, written to a
  `thoughtcapture-*.wav` file in the system temp directory only for
  transcription, and deleted in a `finally` block afterwards (tested for success
  and failure).
- **Never committed.** `.gitignore` excludes audio files (`.wav`, `.mp3`, `.m4a`,
  `.flac`, `.ogg`, `.opus`, `.webm`, ...), `notes/`, `recordings/`, `transcripts/`
  and `*.transcript.*`. By default notes are stored outside the repository in
  `%LOCALAPPDATA%\ThoughtCapture\notes`.
- **Plaintext at rest.** Notes are ordinary Markdown files in your user profile;
  ThoughtCapture does not encrypt them.

## Tests

```powershell
python -m pytest
```

The automated suite covers note rendering and atomic writes, temp WAV
cleanup on success and failure, recorder device selection and frame capture
(fake `sounddevice`), faster-whisper argument handling and error wrapping (fake
model), Ollama request/response handling and failure modes (fake HTTP session),
the full pipeline ordering (raw note exists before the formatter is called),
and the terminal flow (fakes for the recorder, transcriber and formatter).

The unit tests do **not** require a microphone, network connection, Whisper model
or Ollama server. Live behaviour depends on your audio device, model download
and local Ollama installation.

## Project structure

```text
thoughtcapture/
  __init__.py      version
  __main__.py      python -m thoughtcapture entry point
  config.py        constants, paths, environment overrides
  recorder.py      sounddevice microphone capture and device checks
  audio.py         temporary 16-bit WAV writing/reading and cleanup
  transcribe.py    faster-whisper Small, CPU INT8
  formatter.py     local Ollama REST formatting + prompt + output cleaning
  notes.py         note rendering, timestamped names, atomic replace
  pipeline.py      record -> transcribe -> delete audio -> save raw -> format
  cli.py           terminal interface and dependency wiring
tests/             pytest suite
requirements.txt       runtime dependencies
requirements-dev.txt   runtime dependencies + pytest
pyproject.toml         pytest configuration
```

## Limitations (v0.1)

- **Terminal only.** No GUI, editor, search, tags, playback, note browser,
  database, authentication, cloud sync, global hotkey or wake word.
- **One recording at a time.** Pressing Enter starts and stops the single
  microphone stream; there is no level meter or pause/resume.
- **Default input device only.** The CLI does not offer device selection; a
  programmatic caller can pass `SoundDeviceRecorder(device=...)`. Capture is
  fixed at 16 kHz mono float32; devices that cannot open at 16 kHz will produce a
  microphone error message.
- **Empty or silent recordings are rejected.** Recordings shorter than 0.25 s or
  with a peak below about -80 dBFS (for example from a muted microphone) are
  treated as "no usable audio" and nothing is transcribed or saved.
- **Whole recording is held in memory.** There is no maximum duration or
  streaming transcription; very long recordings use RAM proportional to their
  length.
- **Whisper model needs a first-run download.** Without internet on first use,
  transcription fails with a clear message and no note is saved. Model loading
  (a few seconds on this machine) is not included in `transcription_seconds`.
- **CPU only.** faster-whisper runs on CPU in INT8 by design; the GPU is not used
  for transcription. Auto language detection is the default; pass
  `--language en` for faster, more predictable English transcription.
- **PyAV workaround.** faster-whisper 1.2.1's file decoder fails with PyAV 19
  (`av.open(..., metadata_errors=...)` was removed). ThoughtCapture decodes its
  own 16 kHz WAV with the standard library and passes a float32 NumPy array to
  faster-whisper, which bypasses that decoder.
- **Ollama must be running.** Formatting has a 3.05 s connect timeout and a 120 s
  read timeout. Connection failures, missing models, timeouts, HTTP errors and
  empty or invalid responses all fall back to the original transcript.
- **Formatting quality is model-dependent.** `gemma3:1b` is a small model: it may
  ignore instructions, add boilerplate headings or metadata such as
  "Date: (Not specified)", paraphrase, or drop filler words. It runs with
  temperature 0.2; the original transcript is always kept verbatim beneath the
  formatted text so nothing is lost. Formatting latency depends on whether the
  model is already loaded in Ollama (first call can be much slower).
- **Fallback is all-or-nothing.** A note either has the formatted version or the
  raw transcript; partial formatting is not merged.
- **Hard-kill edge cases.** If the process is killed mid-formatting, the raw
  note is already saved and stays on disk (with `formatted: false` and
  `format_error: null`). If the process is killed mid-transcription, an orphaned
  `thoughtcapture-*.wav` can remain in the system temp directory; it is not
  cleaned up on the next run in v0.1.
- **No retention or cleanup of notes.** Every saved note stays in the notes
  folder until you delete it.
- **Console encoding.** Terminal status messages are ASCII; note content is
  UTF-8 Markdown.

## Troubleshooting

- `Microphone unavailable: No microphone (input device) found.` - connect or
  enable a microphone, and check Windows Settings > Privacy & security >
  Microphone.
- `Recording contained no usable audio` - the microphone may be muted, set as a
  disabled input, or not picking up sound. Check the input level in Windows
  sound settings.
- `Formatting: failed ... Ollama is not reachable` - start Ollama
  (`ollama serve`) or check `THOUGHTCAPTURE_OLLAMA_URL`; the transcript is still
  saved.
- `Ollama returned HTTP 404 ... Run 'ollama pull gemma3:1b'` - the configured
  model is not installed locally.
- First transcription takes minutes and prints Hugging Face download messages -
  the Whisper `small` model is being downloaded once; later runs use the cache.
