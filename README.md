<p align="center">
  <img src="app/app-icon.svg" width="128" alt="SubThx icon">
</p>

<h1 align="center">SubThx</h1>

<p align="center"><b>Syncs audiobooks to their book text, retimes existing subtitles, and transcribes anime and video into subtitles.</b><br>A Rust port of SubPlz's alignment. No Python or PyTorch: the models run on ONNX Runtime.</p>

<p align="center"><img src="docs/screenshots/queue.webp" alt="SubThx: a job in progress, an anime episode and a finished audiobook sync" width="900"></p>

## What it does

- **sync**: audio + a text source → subtitles timed to the audio. Works with books (`epub`, `txt`) or existing subtitles (`srt`, `vtt`, `ass`, or embedded video tracks), retiming them to the audio without breaking their original line splits.
- **gen**: audio or video → subtitles from scratch. Supports `--word-timestamps` across all model families, speaker-aware `pyannote` VAD, and automatic Japanese punctuation/sentence splitting (`ja-punct`) for Parakeet/Kitsune models.

Works with `m4b`, `mp3`, `flac`, `ogg`, `opus`, `wav`, `mp4`, `mkv`, `webm` and more (`ffmpeg` in `PATH` is used as a fallback for some formats).

## Ways to use it

- **Desktop app** (`subthx-gui.exe`, Windows): drop files or a folder, files sort themselves into books/episodes, and models download right from the menu.
- **CLI** (`subthx.exe`): `subthx sync` and `subthx gen` for scripts and batch jobs.
- **HTTP server** (`subthx.exe serve`): keeps models loaded on `127.0.0.1:7865` and serves jobs over HTTP (OpenAPI reference at `/docs`).
- **mpv plugin** (`tools/mpv/subthx.lua`): generate or retime subtitles (including live chunked transcription for torrents and streams) directly inside mpv via the local HTTP server.

<p align="center"><img src="docs/screenshots/start.webp" alt="SubThx: empty window" width="700"></p>

## Install and run

Download the latest zip from the [releases page](https://github.com/Kellenok/SubThx/releases). Each release is a single zip (`subthx-<version>-windows-x64.zip`) containing `subthx-gui.exe`, `subthx.exe`, the ONNX Runtime DLLs (keep them next to the executables), and `SHA256SUMS.txt`.

**Desktop app.** Run `subthx-gui.exe`, open the model menu and download a model. On NVIDIA GPUs, selecting CUDA offers a one-time download of the CUDA libraries (~0.9 GB).

**Command line.** `subthx.exe` automatically downloads the model, VAD, and Japanese punctuation model on first use into a `models` folder next to it (`--device` defaults to `cuda`; use `--device cpu` without an NVIDIA GPU).

```bash
# Sync an audiobook with its book (epub, txt)
subthx.exe sync "book.m4b" "book.epub" --output-dir out --device cpu

# Retime existing subtitles (srt, vtt, ass) to a video without changing line splits
subthx.exe sync "episode.mkv" "episode.ja.srt"

# Generate subtitles from scratch (with optional word-level timestamps)
subthx.exe gen "episode.mkv" --asr whisper-ja-anime-v0.3
subthx.exe gen "episode.mkv" --asr kanaria-v1.0 --word-timestamps

# Run the local HTTP server
subthx.exe serve --models models --device cuda
```

Run `subthx.exe sync --help` or `subthx.exe gen --help` for all options (`-d <folder>` batch-processes folders, `-r` recurses into subfolders; `--batch-size` overrides automatic VRAM/RAM batch sizing).

## Which model to pick

- **Audiobook sync & subtitle retiming:** `kitsune-p0.05b` is more than enough and runs fast even on CPU.
- **Generating Japanese subs (anime / YouTube / drama):** `whisper-ja-anime-v0.3` for top accuracy, `kanaria-v1.0` for ultra-fast (~1080x) and compact (540 MB) transcription, or `haas-ja-v1.5` for a strong Parakeet-TDT alternative.
- **European & multilingual:** `whisper-thewhisper-large-v3-turbo`, `cohere-2.0`, `parakeet-ultra`, or `whisper-large-v3-turbo`.

See the full 5-domain Japanese ASR benchmark in [docs/benchmarks/ja-models-2026-12-06.md](docs/benchmarks/ja-models-2026-12-06.md) and model sources/licenses in [docs/MODELS.md](docs/MODELS.md). Kitsune is CC BY-NC 4.0 (non-commercial use only).

## Compared with SubPlz

SubThx is a Rust port of the synchronization in [SubPlz](https://github.com/kanjieater/SubPlz) by KanjiEater (MIT). On identical transcripts the alignment matches SubPlz byte for byte, and every stage is tested against SubPlz's own output.

| | SubPlz (v4.0.0) | SubThx |
|---|---|---|
| Runtime | Python, PyTorch, ffmpeg | single Rust binary; ffmpeg only as fallback |
| Interface | command line | desktop app, CLI, HTTP API |
| Models | separate setup | auto-downloaded with sha256 checksums |
| Whisper batching | none: one chapter at a time | batched ONNX inference |

One 7.5-hour audiobook on an RTX 4070 / Ryzen 7800X3D, synced with book text:

| | SubPlz, Python, CUDA | SubThx, Rust, CUDA | SubThx, Rust, CPU |
|---|---|---|---|
| model | Whisper tiny, 75.5 MB | Kitsune 0.05B, 104.6 MB | Kitsune 0.05B, 100.7 MB |
| model load | 2.27 s | 0.41 s | 0.30 s |
| audio decoding | 27.0 s | 2.32 s | 2.48 s |
| VAD | 66.8 s | 1.62 s | 9.06 s |
| ASR | 546.0 s | 3.07 s | 55.69 s |
| alignment | 14.3 s | 0.48 s | 0.49 s |
| writing the file | 0.01 s | 0.01 s | 0.01 s |
| other (queue, HTTP) | 0 s | 0.16 s | 0.25 s |
| **total** | **656.4 s** | **8.07 s** | **68.28 s** |
| peak VRAM | 0.9 GB | 0.6 GB | 0 GB |
| cues | 6,414 | 7,937 | 7,939 |
| book match | 98.81% | 99.80% | 99.78% |
| extra text | 3.42% | 1.25% | 1.48% |

SubPlz is the reason this project exists. Its algorithms and test fixtures are the reference for everything here.

## Build from source

```bash
cargo build --release                                   # CLI and server: target/release/subthx.exe
cd app && npm install && npx tauri build --no-bundle    # desktop app: target/release/subthx-app.exe
```

`tools/package.ps1` builds both and packages `dist/subthx-<version>-windows-x64.zip` with ONNX Runtime DLLs and checksums.

- Rust tests: `cargo test` (integration tests in `tests/` compare against SubPlz fixtures).
- Frontend: `app/` (Tauri 2 + Vite).
- Benchmarks and export scripts: `tools/`.
- Architecture overview: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Acknowledgements

- [SubPlz](https://github.com/kanjieater/SubPlz) by KanjiEater: the synchronization this project ports.
- The authors of the models listed in [docs/MODELS.md](docs/MODELS.md).
