//! Audio -> speech chunks (FireRedVAD) -> text (Parakeet or Kitsune) ->
//! per-chapter transcripts, following SubPlz's ParakeetModel
//! `transcribe_audio_subs_fast` (single-pass branch). Models are loaded once
//! in an [`Engine`] and reused for every audio file.

use crate::asr::{Chunk, Parakeet};
use crate::batch::{py_strip, Cue, Transcript};
use crate::kitsune::Kitsune;
use crate::vad::{self, round3, Device};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AsrModel {
    Kitsune(String),
    /// a parakeet-tdt-0.6b-v3 derivative in `models/parakeet-<name>` (128 mel bins)
    ParakeetV3(String),
    /// NVIDIA parakeet-tdt-ja in `models/parakeet-ja` (80 mel bins)
    ParakeetJa,
    /// Haas-ja-v1.0 (FastConformer + KDA + TDT) in `models/haas-<name>` (128 mel bins)
    Haas(String),
    /// an optimum ONNX export of a Whisper model in `models/whisper-<name>`
    Whisper(String),
    /// Cohere Transcribe 2.0 (`cohere-2.0-nano` / `cohere-2.0`) in `models/cohere-<name>`
    Cohere(String),
    /// Kanaria (Parakeet-Inc/kanaria, 262M stateless RNN-T) in `models/kanaria-<ver>` (Kaldi 80-bin fbank)
    Kanaria(String),
}

impl std::fmt::Display for AsrModel {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            AsrModel::Kitsune(size) => write!(f, "kitsune-{size}"),
            AsrModel::ParakeetV3(name) => write!(f, "parakeet-{name}"),
            AsrModel::ParakeetJa => write!(f, "parakeet-ja"),
            AsrModel::Haas(name) => write!(f, "haas-{name}"),
            AsrModel::Whisper(name) => write!(f, "whisper-{name}"),
            AsrModel::Cohere(name) => write!(f, "cohere-{name}"),
            AsrModel::Kanaria(ver) => write!(f, "kanaria-{ver}"),
        }
    }
}

impl std::str::FromStr for AsrModel {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "kitsune-p0.05b" | "kitsune-p0.1b" | "kitsune-p0.3b" => Ok(AsrModel::Kitsune(s["kitsune-".len()..].to_string())),
            "parakeet-ultra" | "parakeet-redux" => Ok(AsrModel::ParakeetV3(s["parakeet-".len()..].to_string())),
            "parakeet-ja" => Ok(AsrModel::ParakeetJa),
            "haas-ja-v1.0" | "haas-ja-v1.5" => Ok(AsrModel::Haas(s["haas-".len()..].to_string())),
            "whisper-ja-anime-v0.3" | "whisper-ja-760m" | "whisper-large-v3-turbo" | "whisper-thewhisper-large-v3-turbo" => Ok(AsrModel::Whisper(s["whisper-".len()..].to_string())),
            "cohere-2.0-nano" | "cohere-2.0" => Ok(AsrModel::Cohere(s["cohere-".len()..].to_string())),
            "kanaria-v1.0" => Ok(AsrModel::Kanaria(s["kanaria-".len()..].to_string())),
            _ => Err(format!("unknown ASR model {s:?} ({})", CATALOG.iter().map(|m| m.id).collect::<Vec<_>>().join(", "))),
        }
    }
}

/// A speech recognition model the app can offer.
pub struct ModelInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub family: &'static str,
    /// ISO 639-1 codes of the subtitle languages it transcribes
    pub languages: &'static [&'static str],
}

/// Every model subthx knows, installed or not. New families (Whisper,
/// Moonshine, …) add entries here and an [`Asr`] backend.
pub const CATALOG: &[ModelInfo] = &[
    ModelInfo { id: "kitsune-p0.05b", name: "Kitsune 0.05B", family: "kitsune", languages: &["ja"] },
    ModelInfo { id: "kitsune-p0.1b", name: "Kitsune 0.1B", family: "kitsune", languages: &["ja"] },
    ModelInfo { id: "kitsune-p0.3b", name: "Kitsune 0.3B", family: "kitsune", languages: &["ja"] },
    ModelInfo { id: "kanaria-v1.0", name: "Kanaria v1.0", family: "kanaria", languages: &["ja"] },
    ModelInfo { id: "parakeet-ja", name: "Parakeet JA", family: "parakeet", languages: &["ja"] },
    ModelInfo { id: "haas-ja-v1.5", name: "Haas JA v1.5", family: "haas", languages: &["ja"] },
    ModelInfo { id: "haas-ja-v1.0", name: "Haas JA v1.0", family: "haas", languages: &["ja"] },
    ModelInfo { id: "parakeet-ultra", name: "Parakeet Ultra", family: "parakeet", languages: V3_LANGUAGES },
    ModelInfo { id: "parakeet-redux", name: "Parakeet Redux", family: "parakeet", languages: V3_LANGUAGES },
    ModelInfo { id: "whisper-ja-anime-v0.3", name: "Whisper JA Anime v0.3", family: "whisper", languages: &["ja"] },
    ModelInfo { id: "whisper-ja-760m", name: "Whisper JA 760M", family: "whisper", languages: &["ja"] },
    ModelInfo { id: "whisper-large-v3-turbo", name: "Whisper Large v3 Turbo", family: "whisper", languages: WHISPER_LANGUAGES },
    // the languages of its model card: the fine-tune lost Japanese (it writes romaji)
    ModelInfo { id: "whisper-thewhisper-large-v3-turbo", name: "TheWhisper Large v3 Turbo", family: "whisper", languages: THEWHISPER_LANGUAGES },
    ModelInfo { id: "cohere-2.0-nano", name: "Cohere Transcribe 2.0 Nano", family: "cohere", languages: COHERE_LANGUAGES },
    ModelInfo { id: "cohere-2.0", name: "Cohere Transcribe 2.0", family: "cohere", languages: COHERE_LANGUAGES },
];

const COHERE_LANGUAGES: &[&str] = &["ja", "en", "zh", "ko", "de", "es", "fr", "it", "pt", "nl", "pl", "el", "ar", "vi"];

/// 30 s windows per Whisper batch: 8 is nearly the speed of 16 on the fused
/// encoder (SUBTHX_WHISPER_BATCH overrides).
fn whisper_batch(asked: usize, _device: Device) -> usize {
    std::env::var("SUBTHX_WHISPER_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(asked.min(8))
}

/// Whisper windows per batch on DirectML from the video memory left once the
/// model is loaded (RTX 4070, turbo: 2.9 GiB in all at 4, 3.9 at 8, a step costs
/// the same whatever the size, so a bigger batch is faster: 19.5 s, 11.6 s, 8.2 s
/// at 4, 8, 16 on 15 minutes).
fn whisper_dml_batch(free: u64) -> usize {
    match free >> 30 {
        4.. => 8,
        2..4 => 4,
        _ => 2,
    }
}

/// The largest power of two in 2..=max whose memory (`base` + `per` MiB per
/// utterance) fits in 60% of `free` bytes: the rest is for the desktop and
/// other programs.
pub fn fit_batch(free: u64, base: u64, per: u64, max: usize) -> usize {
    let usable = (free / (1 << 20) * 3 / 5).saturating_sub(base) / per;
    let mut n = 2;
    while n * 2 <= max && (n as u64 * 2) <= usable {
        n *= 2;
    }
    n
}

/// Utterances per ASR batch when none is asked for: as many as the free memory
/// of the device allows, at most the size where more stops being faster.
/// Returns the batch and a note on what it was chosen from.
fn default_batch(device: Device) -> (usize, String) {
    const MIB: u64 = 1 << 20;
    match device {
        // Kitsune 0.05B on the RTX 4070: 1.0 GB + 55 MiB per utterance
        Device::DirectMl => match crate::sysmem::free_vram(false) {
            Some(free) => (fit_batch(free, 1000, 55, 64), format!("{} MiB of video memory free", free / MIB)),
            None => (16, "video memory unknown".into()),
        },
        // 1.3 GB + 80 MiB per utterance. 16 is 8% slower than 32 and 32 is as fast
        // as 64 (RTX 4070, 7.5 h book): 32 only on a 16 GB card or bigger
        Device::Cuda => match crate::sysmem::free_vram(true) {
            Some(free) => (fit_batch(free, 1300, 80, if free >= 14 << 30 { 32 } else { 16 }), format!("{} MiB of video memory free", free / MIB)),
            None => (16, "video memory unknown".into()),
        },
        // 8 uses ~0.9 GB, 16 is 13% faster for 0.8 GB more and 32 is no faster
        Device::Cpu => match crate::sysmem::available_ram() {
            Some(free) => {
                let gib = free / (MIB * 1024);
                let n = match gib {
                    16.. => 16,
                    4..16 => 8,
                    3 => 4,
                    _ => 2,
                };
                (n, format!("{gib} GiB of memory free"))
            }
            None => (8, "memory unknown".into()),
        },
    }
}

/// The files a Whisper export loads.
pub const WHISPER_FILES: [&str; 3] = [
    // tools/whisper_onnx.py, tools/dump_whisper.py
    "onnx/encoder_kv_fp16.onnx",
    "onnx/decoder_fp16.onnx",
    "mel_filters.npy",
];

/// Whether the model breaks its transcript into lines itself (Whisper, by
/// timestamps): its cues need no regrouping after the fact.
pub fn breaks_lines(asr: &AsrModel) -> bool {
    model_info(asr).family == "whisper"
}

/// The languages of multilingual Whisper (openai `LANGUAGES`, without the
/// odd codes "jw" and "haw").
const WHISPER_LANGUAGES: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs",
    "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk",
    "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu",
    "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "ln", "ha", "ba", "su", "yue",
];

/// TheStageAI/thewhisper-large-v3-turbo (v3) languages.
const THEWHISPER_LANGUAGES: &[&str] = &[
    "en", "ar", "bg", "bn", "cs", "da", "de", "el", "es", "et", "fa", "fi", "fr", "hi", "hr", "hu", "id", "it", "ja", "ko", "lt", "lv", "ms", "mt",
    "nl", "no", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "th", "tl", "tr", "uk", "vi", "zh",
];

/// The 25 European languages of parakeet-tdt-0.6b-v3.
const V3_LANGUAGES: &[&str] = &["bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk"];

/// (encoder file, decoder file, encoder on the CPU?) of a v3 model on `device`.
/// Ultra: fp16 encoder on GPUs, int8 on the CPU. Redux ships a 2-bit
/// encoder the CUDA provider cannot run; on GPUs it uses the same weights
/// repacked as 4-bit (tools/repack_redux.py). An fp32 or fp16 decoder (not
/// the int8 one) keeps a batch's transcripts independent of each other.
pub fn parakeet_v3_files(dir: &Path, device: Device) -> (&'static str, &'static str, bool) {
    let gpu = device != Device::Cpu;
    // on GPUs: the slimmed fp16 decoder (tools/slim_parakeet_v3.py), if made
    let dec = if gpu && dir.join("decoder_joint-model.fp16.onnx").exists() {
        "decoder_joint-model.fp16.onnx"
    } else {
        "decoder_joint-model.onnx"
    };
    for (file, on_gpu) in [
        ("encoder-model.w4.fp16.onnx", true),
        ("encoder-model.w4.onnx", true),
        ("encoder-model.fp16.onnx", true),
        ("encoder-model.w2a8.onnx", false),
        ("encoder-model.int8.onnx", false),
    ] {
        if on_gpu == gpu && dir.join(file).exists() {
            return (file, dec, !on_gpu);
        }
    }
    // a GPU without a GPU encoder: the CPU one
    let enc = if dir.join("encoder-model.w2a8.onnx").exists() { "encoder-model.w2a8.onnx" } else { "encoder-model.int8.onnx" };
    (enc, dec, true)
}

/// (encoder file, decoder file) of a Haas ONNX export (Sanami/haas-ja-onnx layout)
/// on `device`: fp16 on GPUs, int8dyn_mm on CPU, with fallbacks if only one variant is present.
pub fn haas_files(dir: &Path, device: Device) -> (&'static str, &'static str) {
    let order: &[(&str, &str)] = if device != Device::Cpu {
        &[
            ("fp16/encoder.onnx", "fp16/decoder_joint.onnx"),
            ("fp32/encoder.onnx", "fp32/decoder_joint.onnx"),
            ("int8wo/encoder.onnx", "int8wo/decoder_joint.onnx"),
            ("int8dyn_mm/encoder.onnx", "int8dyn_mm/decoder_joint.onnx"),
            ("int8dyn/encoder.onnx", "int8dyn/decoder_joint.onnx"),
            ("int4/encoder.onnx", "int4/decoder_joint.onnx"),
            ("encoder.onnx", "decoder_joint.onnx"),
        ]
    } else {
        &[
            ("int8dyn_mm/encoder.onnx", "int8dyn_mm/decoder_joint.onnx"),
            ("int8dyn/encoder.onnx", "int8dyn/decoder_joint.onnx"),
            ("int8wo/encoder.onnx", "int8wo/decoder_joint.onnx"),
            ("int4/encoder.onnx", "int4/decoder_joint.onnx"),
            ("fp32/encoder.onnx", "fp32/decoder_joint.onnx"),
            ("fp16/encoder.onnx", "fp16/decoder_joint.onnx"),
            ("encoder.onnx", "decoder_joint.onnx"),
        ]
    };
    for &(enc, dec) in order {
        if dir.join(enc).exists() && dir.join(dec).exists() {
            return (enc, dec);
        }
    }
    order[0]
}

pub fn model_info(asr: &AsrModel) -> &'static ModelInfo {
    let id = asr.to_string();
    CATALOG.iter().find(|m| m.id == id).expect("every AsrModel is in the catalog")
}

/// The Kitsune file used on `device`: fp16 with fp32 attention scores on
/// GPUs, int8 matmuls (fp32 convs) on the CPU.
pub fn kitsune_file(dir: &Path, device: Device) -> &'static str {
    if device != Device::Cpu {
        "model.mixed16b.onnx"
    } else if dir.join("model.int8.onnx").exists() {
        "model.int8.onnx"
    } else {
        "model.fp32.onnx"
    }
}

/// Bytes on disk of what `asr` loads on `device` (None: not installed).
pub fn model_size(models: &Path, asr: &AsrModel, device: Device) -> Option<u64> {
    match asr {
        AsrModel::Kitsune(size) => {
            let dir = models.join(format!("kitsune-{size}"));
            std::fs::metadata(dir.join(kitsune_file(&dir, device))).ok().map(|m| m.len())
        }
        AsrModel::Kanaria(ver) => {
            let dir = models.join(format!("kanaria-{ver}"));
            let enc = crate::kanaria::encoder_file(&dir, device);
            let join = crate::kanaria::joiner_file(&dir);
            let size = |f: &str| std::fs::metadata(dir.join(f)).ok().map(|m| m.len());
            Some(size(enc)? + size("decoder.onnx")? + size(join)? + size("tokens.txt")?)
        }
        AsrModel::ParakeetV3(name) => {
            let dir = models.join(format!("parakeet-{name}"));
            let (enc, dec, _) = parakeet_v3_files(&dir, device);
            let size = |f: &str| std::fs::metadata(dir.join(f)).ok().map(|m| m.len());
            Some(size(enc)? + size(dec)? + size(&format!("{dec}.data")).unwrap_or(0))
        }
        AsrModel::ParakeetJa => {
            let dir = models.join("parakeet-ja");
            let size = |f: &str| std::fs::metadata(dir.join(f)).ok().map(|m| m.len());
            Some(size("encoder-model.fp16.onnx")? + size("decoder_joint-model.fp16.onnx")?)
        }
        AsrModel::Haas(name) => {
            let dir = models.join(format!("haas-{name}"));
            let (enc, dec) = haas_files(&dir, device);
            let size = |f: &str| std::fs::metadata(dir.join(f)).ok().map(|m| m.len());
            let tok = size("tokenizer.model").or_else(|| size("vocab.txt"))?;
            Some(size(enc)? + size(&format!("{enc}.data")).unwrap_or(0) + size(dec)? + size(&format!("{dec}.data")).unwrap_or(0) + tok)
        }
        AsrModel::Whisper(name) => {
            let dir = models.join(format!("whisper-{name}"));
            WHISPER_FILES.iter().map(|f| std::fs::metadata(dir.join(f)).ok().map(|m| m.len())).sum()
        }
        AsrModel::Cohere(name) => {
            let dir = models.join(format!("cohere-{name}"));
            let size = |f: &str| std::fs::metadata(dir.join(f)).ok().map(|m| m.len());
            Some(
                size("encoder.fp16.onnx")?
                    + size("encoder.fp16.onnx.data").unwrap_or(0)
                    + size("decoder.fp16.onnx")?
                    + size("decoder.fp16.onnx.data").unwrap_or(0)
                    + size("tokenizer.json")?
                    + size("cohere_config.json")?,
            )
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VadModel {
    #[default]
    Pyannote,
    Firered,
}

impl std::fmt::Display for VadModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VadModel::Pyannote => f.write_str("pyannote"),
            VadModel::Firered => f.write_str("firered"),
        }
    }
}

impl std::str::FromStr for VadModel {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "pyannote" => Ok(VadModel::Pyannote),
            "firered" | "fireredvad" => Ok(VadModel::Firered),
            other => Err(format!("unknown VAD '{other}'; expected pyannote or firered")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub asr: AsrModel,
    pub vad: VadModel,
    pub device: Device,
    /// holds pyannote-vad/, firered_vad*.onnx, firered_vad_cmvn.json, nemo80_fbanks.npy, kitsune-*/
    pub models: PathBuf,
    /// utterances per ASR batch; None = chosen from the free memory of the device
    pub batch_size: Option<usize>,
}

/// Chapter span in seconds (as ffprobe reports it).
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub start: f64,
    pub end: f64,
}

/// Processing step reported by [`Engine::transcribe_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Decode,
    Vad,
    Asr,
}

#[derive(Default, Debug, Clone)]
pub struct Timings {
    pub decode: f64,
    pub vad: f64,
    pub asr: f64,
    pub chunks: usize,
    pub audio_seconds: f64,
}

enum Asr {
    Parakeet(Parakeet),
    Kitsune(Kitsune),
    Whisper(crate::whisper::Whisper),
    Cohere(crate::cohere::Cohere),
    Kanaria(crate::kanaria::Kanaria),
}

enum Vad {
    FireRed {
        cmvn: vad::Cmvn,
        fbank: vad::Fbank,
        model: vad::Model,
    },
    Pyannote(crate::pyannote_vad::PyannoteVad),
}

pub struct Engine {
    vad: Vad,
    asr: Asr,
    ja_punct: Option<crate::ja_punct::JaPunct>,
    /// models dir to lazily load `ja-punct` on first `gen` call (skipped for `sync`)
    ja_punct_dir: Option<PathBuf>,
    /// what the model speaks: picks the audio track of a multi-track file
    languages: &'static [&'static str],
    /// the language of the next transcription, when set (see `set_language`)
    language: Option<String>,
    batch_size: usize,
    device: Device,
    /// generate word-level timestamps (one cue per word)
    pub word_timestamps: bool,
    /// apply `ja-punct` sentence splitting (enabled for `gen`, disabled for `sync`)
    pub punct: bool,
    /// seconds spent loading the models
    pub load_seconds: f64,
}

/// The error of a model that is not downloaded (the clients word it).
pub const MODEL_MISSING: &str = "model_missing";

impl Engine {
    pub fn load(cfg: &Config) -> Result<Engine, String> {
        // not downloaded yet: say so, not the OS's "file not found"
        let has_pyannote = crate::pyannote_vad::PyannoteVad::exists(&cfg.models);
        let has_firered = cfg.models.join("firered_vad.onnx").exists();
        if model_size(&cfg.models, &cfg.asr, cfg.device).is_none() || (!has_pyannote && !has_firered) {
            return Err(MODEL_MISSING.into());
        }
        let t = Instant::now();
        let use_pyannote = cfg.vad == VadModel::Pyannote && has_pyannote;
        if cfg.vad == VadModel::Pyannote && !has_pyannote {
            eprintln!("pyannote-vad not found in {}; falling back to firered", cfg.models.display());
        }
        let vad = if use_pyannote {
            Vad::Pyannote(crate::pyannote_vad::PyannoteVad::load(&cfg.models, cfg.device)?)
        } else {
            // fp16 halves the VAD model time on GPUs (~0.5% of segment boundaries
            // move by a few frames); the CPU keeps fp32
            let fp16 = cfg.models.join("firered_vad.fp16.onnx");
            let vad_path = if cfg.device != Device::Cpu && fp16.exists() {
                fp16
            } else {
                cfg.models.join("firered_vad.onnx")
            };
            Vad::FireRed {
                cmvn: vad::Cmvn::load(&cfg.models.join("firered_vad_cmvn.json"))?,
                fbank: vad::Fbank::new(),
                model: vad::Model::load(&vad_path, cfg.device)?,
            }
        };
        let mel = cfg.models.join("nemo80_fbanks.npy");
        let asr = match &cfg.asr {
            AsrModel::Kitsune(size) => {
                let dir = cfg.models.join(format!("kitsune-{size}"));
                Asr::Kitsune(Kitsune::load(&dir, kitsune_file(&dir, cfg.device), &mel, cfg.device)?)
            }
            AsrModel::Kanaria(ver) => {
                let dir = cfg.models.join(format!("kanaria-{ver}"));
                Asr::Kanaria(crate::kanaria::Kanaria::load(&dir, cfg.device)?)
            }
            AsrModel::ParakeetV3(name) => {
                let dir = cfg.models.join(format!("parakeet-{name}"));
                let (enc, dec, enc_cpu) = parakeet_v3_files(&dir, cfg.device);
                let enc_device = if enc_cpu { Device::Cpu } else { cfg.device };
                Asr::Parakeet(Parakeet::load_with(
                    &dir,
                    enc,
                    dec,
                    &cfg.models.join("nemo128_fbanks.npy"),
                    enc_device,
                    cfg.device,
                )?)
            }
            AsrModel::ParakeetJa => {
                let dir = cfg.models.join("parakeet-ja");
                Asr::Parakeet(Parakeet::load(&dir, &mel, cfg.device)?)
            }
            AsrModel::Haas(name) => {
                let dir = cfg.models.join(format!("haas-{name}"));
                let (enc, dec) = haas_files(&dir, cfg.device);
                Asr::Parakeet(Parakeet::load_with(
                    &dir,
                    enc,
                    dec,
                    &cfg.models.join("nemo128_fbanks.npy"),
                    cfg.device,
                    cfg.device,
                )?)
            }
            AsrModel::Whisper(name) => {
                let lang = model_info(&cfg.asr).languages[0];
                let mut m = crate::whisper::Whisper::load(&cfg.models.join(format!("whisper-{name}")), lang, cfg.device)?;
                // TheStage's fine-tune lost timestamps: with them it drops
                // text (English WER 10.7% against 8.5% without, on an hour
                // of This American Life; turbo: 8.0% / 7.8%)
                m.set_timestamps(!name.starts_with("thewhisper"));
                Asr::Whisper(m)
            }
            AsrModel::Cohere(name) => {
                let lang = model_info(&cfg.asr).languages[0];
                Asr::Cohere(crate::cohere::Cohere::load(&cfg.models.join(format!("cohere-{name}")), &cfg.models, cfg.device, lang)?)
            }
        };
        let ja_punct_dir = if !breaks_lines(&cfg.asr)
            && model_info(&cfg.asr).languages == ["ja"]
            && std::env::var("SUBTHX_PUNCT").as_deref() != Ok("0")
            && crate::ja_punct::JaPunct::exists(&cfg.models)
        {
            Some(cfg.models.clone())
        } else {
            None
        };
        Ok(Engine {
            vad,
            asr,
            ja_punct: None,
            ja_punct_dir,
            languages: model_info(&cfg.asr).languages,
            language: None,
            batch_size: cfg.batch_size.inspect(|n| eprintln!("batch size {n} (chosen)")).unwrap_or_else(|| {
                let (mut n, mut why) = default_batch(cfg.device);
                if cfg.device == Device::DirectMl && model_info(&cfg.asr).family == "whisper" {
                    if let Some(free) = crate::sysmem::free_vram(false) {
                        n = whisper_dml_batch(free);
                        why = format!("{} MiB of video memory free", free >> 20);
                    }
                } else if cfg.device != Device::Cpu && model_info(&cfg.asr).family == "cohere" {
                    if let Some(free) = crate::sysmem::free_vram(cfg.device == Device::Cuda) {
                        let is_2b = cfg.asr.to_string() == "cohere-2.0";
                        let cap = if cfg.device == Device::Cuda {
                            if is_2b { 32 } else { 64 }
                        } else if is_2b {
                            16
                        } else {
                            32
                        };
                        n = if is_2b { fit_batch(free, 1000, 75, cap) } else { fit_batch(free, 2200, 45, cap) };
                        why = format!("{} MiB of video memory free", free >> 20);
                    }
                } else if cfg.device != Device::Cpu && model_info(&cfg.asr).family == "kanaria" {
                    if let Some(free) = crate::sysmem::free_vram(cfg.device == Device::Cuda) {
                        n = fit_batch(free, 800, 30, 32);
                        why = format!("{} MiB of video memory free", free >> 20);
                    }
                }
                eprintln!("batch size {n} ({why})");
                n
            }),
            device: cfg.device,
            word_timestamps: false,
            punct: true,
            load_seconds: t.elapsed().as_secs_f64(),
        })
    }

    /// Transcribe in `language` (ISO 639-1) from now on: Whisper's language
    /// token, and the audio track of files that have several.
    pub fn set_language(&mut self, language: &str) -> Result<(), String> {
        match &mut self.asr {
            Asr::Whisper(m) => m.set_language(language)?,
            Asr::Cohere(m) => m.set_language(language)?,
            _ => {}
        }
        self.language = Some(language.to_string());
        Ok(())
    }

    /// Enable or disable word-level timestamps for transcription.
    pub fn set_word_timestamps(&mut self, on: bool) {
        self.word_timestamps = on;
        if let Asr::Whisper(m) = &mut self.asr {
            m.set_word_timestamps(on);
        }
    }

    /// Enable or disable `ja-punct` sentence splitting (disabled for `sync` where book/subtitle text supplies punctuation).
    pub fn set_punct(&mut self, on: bool) {
        self.punct = on;
    }

    /// Lazily load `ja-punct` on first `gen` call when enabled.
    fn ensure_ja_punct(&mut self) -> Result<(), String> {
        if self.punct && !self.word_timestamps && self.ja_punct.is_none() {
            if let Some(dir) = self.ja_punct_dir.take() {
                self.ja_punct = Some(crate::ja_punct::JaPunct::load(&dir, self.device)?);
            }
        }
        Ok(())
    }

    /// Transcribe one audio file and split the cues into `chapters` (the
    /// whole file when empty). Cue times are relative to their chapter.
    pub fn transcribe(&mut self, audio: &Path, chapters: &[Span]) -> Result<(Vec<Transcript>, Timings), String> {
        self.transcribe_with(audio, chapters, &mut |_, _| Ok(()))
    }

    /// Run ASR (plus optional word timestamps or `ja-punct`) on one block of chunks.
    fn run_asr_block(
        &mut self,
        wav: &crate::audio::Pcm,
        chunks: &[Chunk],
        on_batch: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<Vec<(usize, usize, String)>, String> {
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_ja_punct()?;
        let with_chunks = |texts: Vec<String>| -> Vec<(usize, usize, String)> {
            chunks.iter().zip(texts).map(|(c, t)| (c.start, c.end, t)).collect()
        };
        let use_punct = self.punct && self.ja_punct.is_some();
        match &mut self.asr {
            Asr::Parakeet(m) => {
                if self.word_timestamps {
                    Ok(m
                        .transcribe_words_with(wav, chunks, self.batch_size, on_batch)?
                        .into_iter()
                        .flat_map(|words| words.into_iter().map(|w| (w.start_sample, w.end_sample, w.text)))
                        .collect())
                } else if use_punct {
                    let per_chunk = m.transcribe_tokens_with(wav, chunks, self.batch_size, on_batch)?;
                    self.ja_punct.as_mut().unwrap().split_chunks(chunks, &per_chunk)
                } else {
                    Ok(with_chunks(m.transcribe_with(wav, chunks, self.batch_size, on_batch)?))
                }
            }
            Asr::Kitsune(m) => {
                if self.word_timestamps {
                    Ok(m
                        .transcribe_tokens_with(wav, chunks, self.batch_size, on_batch)?
                        .into_iter()
                        .flat_map(|toks| toks.into_iter().map(|w| (w.start_sample, w.end_sample, w.text)))
                        .collect())
                } else if use_punct {
                    let per_chunk = m.transcribe_tokens_with(wav, chunks, self.batch_size, on_batch)?;
                    self.ja_punct.as_mut().unwrap().split_chunks(chunks, &per_chunk)
                } else {
                    Ok(with_chunks(m.transcribe_with(wav, chunks, self.batch_size, on_batch)?))
                }
            }
            // an encoder-decoder: windows of 30 s, far heavier per item
            Asr::Whisper(m) => Ok(m
                .transcribe_with(wav, chunks, whisper_batch(self.batch_size, self.device), on_batch)?
                .into_iter()
                .map(|u| (u.start, u.end, u.text))
                .collect()),
            Asr::Cohere(m) => {
                if self.word_timestamps {
                    Ok(m
                        .transcribe_words_with(wav, chunks, self.batch_size, on_batch)?
                        .into_iter()
                        .map(|w| (w.start_sample, w.end_sample, w.text))
                        .collect())
                } else {
                    m.transcribe_with(wav, chunks, self.batch_size, on_batch)
                }
            }
            Asr::Kanaria(m) => {
                if self.word_timestamps {
                    Ok(m
                        .transcribe_tokens_with(wav, chunks, self.batch_size, on_batch)?
                        .into_iter()
                        .flat_map(|toks| toks.into_iter().map(|w| (w.start_sample, w.end_sample, w.text)))
                        .collect())
                } else if use_punct {
                    let per_chunk = m.transcribe_tokens_with(wav, chunks, self.batch_size, on_batch)?;
                    self.ja_punct.as_mut().unwrap().split_chunks(chunks, &per_chunk)
                } else {
                    Ok(with_chunks(m.transcribe_with(wav, chunks, self.batch_size, on_batch)?))
                }
            }
        }
    }

    /// [`Engine::transcribe`] reporting `progress(stage, fraction)`; an error
    /// from it (e.g. a cancelled job) stops the run between steps.
    pub fn transcribe_with(
        &mut self,
        audio: &Path,
        chapters: &[Span],
        progress: &mut dyn FnMut(Stage, f64) -> Result<(), String>,
    ) -> Result<(Vec<Transcript>, Timings), String> {
        let mut tm = Timings::default();

        progress(Stage::Decode, 0.0)?;
        let wanted: Vec<&str> = match &self.language {
            Some(l) => vec![l.as_str()],
            None => self.languages.to_vec(),
        };

        let streaming = std::env::var("SUBTHX_STREAMING").as_deref() != Ok("0");
        let utterances = if !streaming {
            let t = Instant::now();
            let wav = crate::audio::decode_pcm_for(audio, &wanted)?;
            tm.decode = t.elapsed().as_secs_f64();
            tm.audio_seconds = wav.len() as f64 / 16000.0;

            progress(Stage::Vad, 0.0)?;
            let t = Instant::now();
            let chunks: Vec<Chunk> = match &mut self.vad {
                Vad::Pyannote(py) => py.segment(&wav)?,
                Vad::FireRed { cmvn, fbank, model } => {
                    let probs = model.probs_audio(&wav, fbank, cmvn)?;
                    let decisions = vad::PostConfig::default().process(&probs);
                    vad::segments_samples(&decisions, wav.len())
                        .into_iter()
                        .map(|(start, end)| Chunk {
                            start,
                            end: end.min(wav.len()),
                        })
                        .filter(|c| c.end > c.start)
                        .collect()
                }
            };
            tm.vad = t.elapsed().as_secs_f64();
            tm.chunks = chunks.len();

            progress(Stage::Asr, 0.0)?;
            let t = Instant::now();
            let n = chunks.len().max(1) as f64;
            let mut on_batch = |done: usize| progress(Stage::Asr, done as f64 / n);
            let utts = self.run_asr_block(&wav, &chunks, &mut on_batch)?;
            tm.asr = t.elapsed().as_secs_f64();
            utts
        } else {
            let dec = crate::audio::decode_streaming(audio, &wanted)?;
            let mut utts: Vec<(usize, usize, String)> = Vec::new();
            let mut emitted_chunks = 0usize;
            let mut n_samples: usize;
            let mut reported_vad = false;
            let mut reported_asr = false;

            if matches!(self.vad, Vad::Pyannote(_)) {
                use crate::pyannote_vad::{PyannoteVad, STEP_SAMPLES, STREAM_BLOCK_WINS, WIN_SAMPLES};
                let mut windows: Vec<(f64, Vec<u8>)> = Vec::new();
                let mut f_step = 0.0f64;
                let mut next_win = 0usize;

                loop {
                    let target_win = next_win + STREAM_BLOCK_WINS;
                    let want_samp = (target_win - 1) * STEP_SAMPLES + WIN_SAMPLES;
                    let t_wait = Instant::now();
                    let (ready, done) = dec.sink.wait_ready(want_samp)?;
                    tm.decode += t_wait.elapsed().as_secs_f64();
                    n_samples = ready;
                    let pcm = crate::audio::Pcm::live(dec.sink.clone(), ready);

                    let mut starts = Vec::new();
                    if done {
                        if ready >= 800 && (next_win == 0 || (next_win - 1) * STEP_SAMPLES + WIN_SAMPLES < ready) {
                            let mut st = next_win * STEP_SAMPLES;
                            while st < ready {
                                starts.push(st);
                                next_win += 1;
                                if st + WIN_SAMPLES >= ready {
                                    break;
                                }
                                st += STEP_SAMPLES;
                            }
                        }
                    } else {
                        while next_win * STEP_SAMPLES + WIN_SAMPLES <= ready {
                            starts.push(next_win * STEP_SAMPLES);
                            next_win += 1;
                        }
                    }

                    if !starts.is_empty() || done {
                        if !reported_vad {
                            progress(Stage::Vad, 0.0)?;
                            reported_vad = true;
                        }
                        let t_vad = Instant::now();
                        if !starts.is_empty() {
                            if let Vad::Pyannote(py) = &mut self.vad {
                                let (new_wins, fs) = py.infer_windows(&pcm, &starts)?;
                                if fs > 0.0 {
                                    f_step = fs;
                                }
                                windows.extend(new_wins);
                            }
                        }
                        let new_chunks: Vec<Chunk> = if !windows.is_empty() && f_step > 0.0 {
                            let partial = PyannoteVad::stitch_windows(&windows, f_step, ready, done);
                            if done {
                                partial.into_iter().skip(emitted_chunks).collect()
                            } else {
                                let safe_end = (((windows.last().unwrap().0 + 8.5).max(0.0)) * 16000.0) as usize;
                                partial
                                    .into_iter()
                                    .skip(emitted_chunks)
                                    .take_while(|c| c.end <= safe_end)
                                    .collect()
                            }
                        } else {
                            Vec::new()
                        };
                        tm.vad += t_vad.elapsed().as_secs_f64();

                        if !new_chunks.is_empty() {
                            if !reported_asr {
                                progress(Stage::Asr, 0.0)?;
                                reported_asr = true;
                            }
                            let block_base = emitted_chunks;
                            emitted_chunks += new_chunks.len();
                            let denom = emitted_chunks.max(1) as f64;
                            let t_asr = Instant::now();
                            let mut on_batch = |b_done: usize| {
                                let frac = if done {
                                    (block_base + b_done) as f64 / denom
                                } else {
                                    ((block_base + b_done) as f64 / denom).min(0.95)
                                };
                                progress(Stage::Asr, frac)
                            };
                            let block_utts = self.run_asr_block(&pcm, &new_chunks, &mut on_batch)?;
                            utts.extend(block_utts);
                            tm.asr += t_asr.elapsed().as_secs_f64();
                        }
                    }

                    if done {
                        break;
                    }
                }
            } else {
                let cfg = vad::PostConfig::default();
                let mut probs: Vec<f32> = Vec::new();
                let mut vad_frames = 0usize;

                loop {
                    let want_frames = vad_frames + vad::BLOCK_FRAMES;
                    let want_samp = vad::frames_samples(want_frames);
                    let t_wait = Instant::now();
                    let (ready, done) = dec.sink.wait_ready(want_samp)?;
                    tm.decode += t_wait.elapsed().as_secs_f64();
                    n_samples = ready;
                    let pcm = crate::audio::Pcm::live(dec.sink.clone(), ready);

                    let avail_frames = vad::Fbank::num_frames(ready);
                    let f1 = if done {
                        avail_frames
                    } else {
                        (avail_frames / vad::MODEL_CHUNK) * vad::MODEL_CHUNK
                    };

                    if f1 > vad_frames || done {
                        if !reported_vad {
                            progress(Stage::Vad, 0.0)?;
                            reported_vad = true;
                        }
                        let t_vad = Instant::now();
                        if f1 > vad_frames {
                            if let Vad::FireRed { cmvn, fbank, model } = &mut self.vad {
                                probs.extend(model.probs_frames(&pcm, fbank, cmvn, vad_frames, f1)?);
                                vad_frames = f1;
                            }
                        }
                        let new_chunks: Vec<Chunk> = if probs.is_empty() {
                            Vec::new()
                        } else if done {
                            let decisions = cfg.process(&probs);
                            vad::segments_samples(&decisions, ready)
                                .into_iter()
                                .map(|(start, end)| Chunk {
                                    start,
                                    end: end.min(ready),
                                })
                                .filter(|c| c.end > c.start)
                                .skip(emitted_chunks)
                                .collect()
                        } else {
                            let (decisions, settled_f) = cfg.process_settled(&probs);
                            let cut_samp = (vad::round3(settled_f as f64 * vad::FRAME_SHIFT_S) * vad::SAMPLE_RATE as f64) as usize;
                            vad::segments_samples(&decisions, ready)
                                .into_iter()
                                .map(|(start, end)| Chunk {
                                    start,
                                    end: end.min(ready),
                                })
                                .filter(|c| c.end > c.start)
                                .skip(emitted_chunks)
                                .take_while(|c| c.end <= cut_samp)
                                .collect()
                        };
                        tm.vad += t_vad.elapsed().as_secs_f64();

                        if !new_chunks.is_empty() {
                            if !reported_asr {
                                progress(Stage::Asr, 0.0)?;
                                reported_asr = true;
                            }
                            let block_base = emitted_chunks;
                            emitted_chunks += new_chunks.len();
                            let denom = emitted_chunks.max(1) as f64;
                            let t_asr = Instant::now();
                            let mut on_batch = |b_done: usize| {
                                let frac = if done {
                                    (block_base + b_done) as f64 / denom
                                } else {
                                    ((block_base + b_done) as f64 / denom).min(0.95)
                                };
                                progress(Stage::Asr, frac)
                            };
                            let block_utts = self.run_asr_block(&pcm, &new_chunks, &mut on_batch)?;
                            utts.extend(block_utts);
                            tm.asr += t_asr.elapsed().as_secs_f64();
                        }
                    }

                    if done {
                        break;
                    }
                }
            }

            dec.finish()?;
            tm.chunks = emitted_chunks;
            tm.audio_seconds = n_samples as f64 / 16000.0;
            utts
        };
        if std::env::var_os("SUBTHX_PROFILE").is_some() {
            if let Asr::Parakeet(m) = &self.asr {
                let p = m.profile;
                eprintln!("  parakeet: mel {:.2}s, encoder {:.2}s, decode loop {:.2}s (decoder runs {:.2}s)", p[0], p[1], p[2], p[3]);
            }
            if let Asr::Whisper(m) = &self.asr {
                let p = m.profile;
                eprintln!("  whisper: features {:.2}s, encoder {:.2}s, decoder {:.2}s, alignment {:.2}s", p[0], p[1], p[2], p[3]);
            }
            if let Asr::Cohere(m) = &self.asr {
                let p = m.profile;
                eprintln!("  cohere: mel {:.2}s, encoder {:.2}s, decoder {:.2}s", p[0], p[1], p[2]);
            }
        }

        // all_segments with absolute times, empty texts dropped
        let mut all: Vec<Cue> = Vec::new();
        for (start, end, text) in utterances {
            let t = py_strip(&text);
            if !t.is_empty() {
                all.push(Cue {
                    start: round3(start as f64 / 16000.0),
                    end: round3(end as f64 / 16000.0),
                    text: t.to_string(),
                });
            }
        }
        let spans: Vec<Span> = if chapters.is_empty() {
            vec![Span {
                start: 0.0,
                end: tm.audio_seconds,
            }]
        } else {
            chapters.to_vec()
        };
        let out = spans
            .iter()
            .map(|sp| Transcript {
                language: "ja".into(),
                segments: all
                    .iter()
                    .filter(|s| sp.start <= s.start && s.start < sp.end)
                    .map(|s| Cue {
                        start: round3(s.start - sp.start),
                        end: round3(s.end - sp.start),
                        text: s.text.clone(),
                    })
                    .collect(),
            })
            .collect();
        Ok((out, tm))
    }
}

#[cfg(test)]
mod batch_tests {
    use super::fit_batch;
    const GIB: u64 = 1 << 30;

    #[test]
    fn batch_follows_free_video_memory() {
        // DirectML: 1000 MiB + 55 MiB per utterance
        assert_eq!(fit_batch(11 * GIB, 1000, 55, 64), 64);
        assert_eq!(fit_batch(5 * GIB, 1000, 55, 64), 32); // a 6 GB card with the desktop on it
        assert_eq!(fit_batch(3 * GIB, 1000, 55, 64), 8);
        assert_eq!(fit_batch(GIB, 1000, 55, 64), 2);
        assert_eq!(fit_batch(0, 1000, 55, 64), 2);
        // CUDA: 1300 MiB + 80 MiB per utterance, at most 16 (32 from a 16 GB card)
        assert_eq!(fit_batch(24 * GIB, 1300, 80, 32), 32);
        assert_eq!(fit_batch(8 * GIB, 1300, 80, 16), 16);
        assert_eq!(fit_batch(6 * GIB, 1300, 80, 16), 16);
        assert_eq!(fit_batch(4 * GIB, 1300, 80, 16), 8);
    }
}
