# Models

subthx downloads its models from the [subthx organization](https://huggingface.co/subthx) on Hugging Face (from the model menu in the app, or by copying the repository contents into the `models` folder). Each repository has a `manifest.json` with the size and sha256 of every file, and every download is checked against it.

## Catalog

| Model | Purpose | Source license |
|---|---|---|
| Kitsune 0.05B / 0.1B / 0.3B (by Multy123) | Japanese, anime and drama | CC BY-NC 4.0 (non-commercial use) |
| Kanaria v1.0 (Parakeet-Inc) | Japanese (262M stateless RNN-T) | Apache-2.0 |
| Haas JA v1.5 (Third Intelligence, ONNX via basyauma-tech) | Japanese (FastConformer + KDA TDT) | Apache-2.0 |
| Cohere Transcribe 2.0 / 2.0 Nano (CohereLabs) | 14 languages (Conformer encoder-decoder) | Apache-2.0 |
| Parakeet TDT 0.6B v3, redux and ultra (NVIDIA, moondream, Olicorne) | 25 European languages | the upstream cards have no license |
| Whisper JA Anime v0.3 (efwkjn, willopcbeta) | Japanese | the upstream cards have no license |
| Whisper Large v3 Turbo (OpenAI, onnx-community) | multilingual | MIT |
| TheWhisper Large v3 Turbo (TheStageAI) | multilingual | CC BY 4.0 |
| Pyannote VAD (`segmentation-3.0` / `community-1`, pyannote) | speaker-aware speech detection (default VAD) | MIT / CC BY 4.0 |
| FireRedVAD (FireRedTeam) | fast speech detection (fallback / `--vad firered`) | Apache-2.0 |
| `ja-punct` (Japanese punctuation restoration) | sentence splitting & punctuation for Kitsune / Haas / Parakeet JA | Apache-2.0 |

Each repository's card on Hugging Face lists its base models, quantization and files.

## Repositories

| Repository | Contents |
|---|---|
| [kitsune-onnx](https://huggingface.co/subthx/kitsune-onnx) | Kitsune 0.05B, 0.1B, 0.3B (CTC, mixed-precision GPU and int8 CPU graphs) and the mel filterbank |
| [kanaria-onnx](https://huggingface.co/subthx/kanaria-onnx) | Kanaria v1.0 (fp16 GPU and q8 CPU encoder, stateless decoder, argmax joiner) |
| [haas-ja-v1.5-onnx](https://huggingface.co/subthx/haas-ja-v1.5-onnx) | Haas JA v1.5 (fp16 for GPU, int8 for CPU, SentencePiece tokenizer, mel filterbank) |
| [cohere-transcribe-2.0-onnx](https://huggingface.co/subthx/cohere-transcribe-2.0-onnx) | Cohere Transcribe 2.0 & 2.0 Nano (fp16 encoder/decoder with fused MHA) and the mel filterbank |
| [parakeet-v3-onnx](https://huggingface.co/subthx/parakeet-v3-onnx) | Parakeet redux and ultra (encoder and decoder graphs for GPU and CPU) and the mel filterbank |
| [whisper-ja-anime-onnx](https://huggingface.co/subthx/whisper-ja-anime-onnx) | Whisper JA Anime v0.3 (encoder and decoder graphs) |
| [whisper-large-v3-turbo-onnx](https://huggingface.co/subthx/whisper-large-v3-turbo-onnx) | Whisper Large v3 Turbo |
| [thewhisper-large-v3-turbo-onnx](https://huggingface.co/subthx/thewhisper-large-v3-turbo-onnx) | TheWhisper Large v3 Turbo |
| [pyannote-vad-onnx](https://huggingface.co/subthx/pyannote-vad-onnx) | Pyannote VAD (`sincnet` and `bilstm`, fp32 and fp16) |
| [firered-vad-onnx](https://huggingface.co/subthx/firered-vad-onnx) | FireRedVAD (fp32 and fp16) and its CMVN file |
| [ja-punct-onnx](https://huggingface.co/subthx/ja-punct-onnx) | Japanese punctuation & sentence-boundary model for non-Whisper Japanese ASR |

The app automatically downloads the VAD models with every ASR model (and `ja-punct` with Japanese Parakeet/Kitsune/Haas models).

## Licenses

Models are not in the repository. Credit the authors listed above when you redistribute a model. Kitsune is CC BY-NC 4.0: non-commercial use only.
