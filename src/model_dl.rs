//! Model downloads from the subthx organization on Hugging Face. Each repo
//! mirrors a part of the models folder: `kitsune-onnx` holds
//! `kitsune-p0.05b/…`, so a file at `<repo>/<path>` goes to `<models>/<path>`.
//! Every repo has a `manifest.json` (sizes and sha256) that the downloads
//! are checked against. A model needs the VAD (firered-vad-onnx) too.

use std::io::{Read, Write};
use std::path::Path;

use serde::Deserialize;

use crate::cuda::Progress;

/// Where a model's files are: `repo` is `<org>/<repo>` on Hugging Face.
/// For subthx repos, `files` is None and `manifest.json` lists every file;
/// for external repos (e.g. Sanami/haas-ja-onnx), `files` lists the pinned
/// (remote_path, size, sha256) entries saved under `<models>/<folder>/`.
pub struct Source {
    pub repo: &'static str,
    pub folder: String,
    pub extra: &'static [&'static str],
    pub extra_repo: Option<&'static str>,
    pub files: Option<&'static [(&'static str, u64, &'static str)]>,
}

/// Pinned files from Sanami/haas-ja-onnx (fp16 for GPU, int8dyn_mm for CPU, SentencePiece tokenizer).
const HAAS_JA_V1_FILES: &[(&str, u64, &str)] = &[
    ("tokenizer.model", 279_711, "9bd7bcdff62e43200001cd4c258d22e475b7b3b1e0f64f8be8e6e046f402f38c"),
    ("fp16/encoder.onnx", 42_205_249, "7a97385c7d83541d43ed2b40549307af8e4618da79c3b2b9c622e47b98e7c0ab"),
    ("fp16/encoder.onnx.data", 1_217_707_520, "7a96f9f6ad721dee4afdc5741ba3c68f10aadb4333c77b1c6b231253b781d25d"),
    ("fp16/decoder_joint.onnx", 146_608, "dff2125313a125ec72cd72679430f062ea4c57daff13b6b31023bb90d52a6bf1"),
    ("fp16/decoder_joint.onnx.data", 19_234_316, "aff781e9a3026b424e29f3307cd02caeec52cbedc81a9923a6b9d5ecd3c386d1"),
    ("int8dyn_mm/encoder.onnx", 3_290_376, "c7b06fc8c46a6f81c19042c951c044f328b146e98bff7ec8b597ce5054ab4d21"),
    ("int8dyn_mm/encoder.onnx.data", 878_346_240, "7f685192e80f31896df46a6230a0d7a2fd3e77eeaa452f5b84c4956383f32301"),
    ("int8dyn_mm/decoder_joint.onnx", 195_374, "f98b6a11912296d7939825cd72ce599fbdcbdbb8f9bf01085aa2c60c37bd0d76"),
    ("int8dyn_mm/decoder_joint.onnx.data", 12_860_952, "fd6e3e4431a3d4aa6264a20376f9e1da7f8667b7817b7ea6edc0ec8de2b7928c"),
];

/// The source of a catalog model (None: not published).
pub fn source(id: &str) -> Option<Source> {
    let sub = |repo: &'static str, extra: &'static [&'static str]| Source {
        repo,
        folder: id.to_string(),
        extra,
        extra_repo: None,
        files: None,
    };
    let s = match id {
        "kitsune-p0.05b" | "kitsune-p0.1b" | "kitsune-p0.3b" => sub("subthx/kitsune-onnx", &["nemo80_fbanks.npy"]),
        "kanaria-v1.0" => sub("subthx/kanaria-onnx", &[]),
        "parakeet-ultra" | "parakeet-redux" => sub("subthx/parakeet-v3-onnx", &["nemo128_fbanks.npy"]),
        "cohere-2.0-nano" | "cohere-2.0" => sub("subthx/cohere-transcribe-2.0-onnx", &["nemo128_fbanks.npy"]),
        "haas-ja-v1.0" => Source {
            repo: "Sanami/haas-ja-onnx",
            folder: id.to_string(),
            extra: &["nemo128_fbanks.npy"],
            extra_repo: Some("subthx/parakeet-v3-onnx"),
            files: Some(HAAS_JA_V1_FILES),
        },
        "whisper-ja-anime-v0.3" => sub("subthx/whisper-ja-anime-onnx", &[]),
        "whisper-large-v3-turbo" => sub("subthx/whisper-large-v3-turbo-onnx", &[]),
        "whisper-thewhisper-large-v3-turbo" => sub("subthx/thewhisper-large-v3-turbo-onnx", &[]),
        _ => return None,
    };
    Some(s)
}

/// Official upstream Hugging Face model page URL for a catalog entry.
pub fn hf_url(id: &str) -> Option<String> {
    let repo = match id {
        "kitsune-p0.05b" => "Multy123/kitsune-transcribe-p0.05b-ja",
        "kitsune-p0.1b" => "Multy123/kitsune-transcribe-p0.1b-ja",
        "kitsune-p0.3b" => "Multy123/kitsune-transcribe-p0.3b-ja",
        "kanaria-v1.0" => "Parakeet-Inc/kanaria",
        "parakeet-ja" => "nvidia/parakeet-tdt_ctc-0.6b-ja",
        "haas-ja-v1.0" => "Sanami/haas-ja-onnx",
        "parakeet-ultra" | "parakeet-redux" => "nvidia/parakeet-tdt-0.6b-v3",
        "cohere-2.0-nano" => "CohereLabs/cohere-transcribe-2.0-nano",
        "cohere-2.0" => "CohereLabs/cohere-transcribe-2.0",
        "whisper-ja-anime-v0.3" => "efwkjn/whisper-ja-anime-v0.3",
        "whisper-ja-760m" => "kotoba-tech/kotoba-whisper-v2.0",
        "whisper-large-v3-turbo" => "openai/whisper-large-v3-turbo",
        "whisper-thewhisper-large-v3-turbo" => "TheStageAI/thewhisper-large-v3-turbo",
        _ => return source(id).map(|s| format!("https://huggingface.co/{}", s.repo)),
    };
    Some(format!("https://huggingface.co/{repo}"))
}

/// The voice activity models every transcription needs (pyannote default + firered fallback).
const VAD_REPO: &str = "subthx/firered-vad-onnx";
const PYANNOTE_VAD_REPO: &str = "subthx/pyannote-vad-onnx";
/// Japanese punctuation restoration / sentence-boundary splitting for non-Whisper JA models.
const JA_PUNCT_REPO: &str = "subthx/ja-punct-onnx";

fn needs_ja_punct(id: &str) -> bool {
    id.starts_with("kitsune-") || id.starts_with("haas-") || id.starts_with("kanaria-") || id == "parakeet-ja"
}

#[derive(Deserialize)]
struct Manifest {
    files: std::collections::BTreeMap<String, Entry>,
}

#[derive(Deserialize)]
struct Entry {
    size: u64,
    sha256: String,
}

fn manifest(agent: &ureq::Agent, repo: &str) -> Result<Manifest, String> {
    let url = format!("https://huggingface.co/{repo}/resolve/main/manifest.json");
    let body = agent
        .get(&url)
        .call()
        .map_err(|e| format!("{url}: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("{url}: {e}"))?;
    serde_json::from_str(&body).map_err(|e| format!("{url}: {e}"))
}

/// The files of `id` that are not in `models` yet, as (repo, remote_path, local_path, size, sha256).
fn wanted(agent: &ureq::Agent, models: &Path, id: &str) -> Result<Vec<(&'static str, String, String, u64, String)>, String> {
    let src = source(id).ok_or_else(|| format!("{id}: not in the model repos"))?;
    let mut out = vec![];
    if let Some(pinned) = src.files {
        for &(remote, size, sha) in pinned {
            out.push((src.repo, remote.to_string(), format!("{}/{remote}", src.folder), size, sha.to_string()));
        }
        if let Some(er) = src.extra_repo {
            if !src.extra.is_empty() {
                let em = manifest(agent, er)?;
                for (path, e) in em.files {
                    if src.extra.contains(&path.as_str()) {
                        out.push((er, path.clone(), path, e.size, e.sha256));
                    }
                }
            }
        }
    } else {
        let main = manifest(agent, src.repo)?;
        for (path, e) in main.files {
            let mine = path.starts_with(&format!("{}/", src.folder)) || src.extra.contains(&path.as_str());
            if mine {
                out.push((src.repo, path.clone(), path, e.size, e.sha256));
            }
        }
    }
    if out.is_empty() {
        return Err(format!("{id}: no files in {}", src.repo));
    }
    // the VAD's files only: the repo's root config.json is for the counter
    let pyannote = manifest(agent, PYANNOTE_VAD_REPO)?;
    for (path, e) in pyannote.files.into_iter().filter(|(p, _)| p.starts_with("pyannote-vad/")) {
        out.push((PYANNOTE_VAD_REPO, path.clone(), path, e.size, e.sha256));
    }
    let vad = manifest(agent, VAD_REPO)?;
    for (path, e) in vad.files.into_iter().filter(|(p, _)| p.starts_with("firered_")) {
        out.push((VAD_REPO, path.clone(), path, e.size, e.sha256));
    }
    if needs_ja_punct(id) {
        let punct = manifest(agent, JA_PUNCT_REPO)?;
        for (path, e) in punct.files.into_iter().filter(|(p, _)| p.starts_with("ja-punct/")) {
            out.push((JA_PUNCT_REPO, path.clone(), path, e.size, e.sha256));
        }
    }
    // files already in place (same size; they only get there verified)
    out.retain(|(_, _, local, size, _)| std::fs::metadata(models.join(local)).map(|m| m.len() != *size).unwrap_or(true));
    Ok(out)
}

/// Check which installed models in `ids` have newer/missing files in their HF
/// manifest (by file size). Network errors are ignored so offline use is silent.
pub fn check_updates(models: &Path, ids: &[String]) -> std::collections::BTreeMap<String, bool> {
    let mut out = std::collections::BTreeMap::new();
    let agent = crate::cuda::agent();
    let mut cache: std::collections::HashMap<&'static str, Option<Manifest>> = std::collections::HashMap::new();
    for id in ids {
        let Some(src) = source(id) else { continue };
        let mut stale = false;
        if let Some(pinned) = src.files {
            for &(remote, size, _) in pinned {
                let local = format!("{}/{remote}", src.folder);
                if std::fs::metadata(models.join(local)).map(|m| m.len() != size).unwrap_or(true) {
                    stale = true;
                    break;
                }
            }
        } else if let Some(m) = cache.entry(src.repo).or_insert_with(|| manifest(&agent, src.repo).ok()).as_ref() {
            let prefix = format!("{}/", src.folder);
            for (path, e) in &m.files {
                if path.starts_with(&prefix) || src.extra.contains(&path.as_str()) {
                    if std::fs::metadata(models.join(path)).map(|md| md.len() != e.size).unwrap_or(true) {
                        stale = true;
                        break;
                    }
                }
            }
        }
        if stale {
            out.insert(id.clone(), true);
        }
    }
    out
}

/// Download the files of `id` that are missing into `models`, each checked
/// against its sha256 before it takes its final name. `progress` is called as
/// bytes arrive; an error from it cancels.
pub fn download(models: &Path, id: &str, progress: &mut dyn FnMut(&Progress) -> Result<(), String>) -> Result<(), String> {
    use sha2::{Digest, Sha256};
    let agent = crate::cuda::agent();
    let src = source(id).ok_or_else(|| format!("{id}: not in the model repos"))?;
    // the Hub counts a download as a request to the repo's root config.json
    // (its download stats); a HEAD is enough, and a missing file is no error
    let mut ping_repos = vec![src.repo, PYANNOTE_VAD_REPO, VAD_REPO];
    if needs_ja_punct(id) {
        ping_repos.push(JA_PUNCT_REPO);
    }
    for repo in ping_repos {
        let _ = agent.head(&format!("https://huggingface.co/{repo}/resolve/main/config.json")).call();
    }
    let files = wanted(&agent, models, id)?;
    let mut st = Progress { total: files.iter().map(|f| f.3).sum(), files: files.len(), stage: "downloading", ..Progress::default() };
    for (i, (repo, remote, local, size, sha)) in files.iter().enumerate() {
        st.file = i + 1;
        let url = format!("https://huggingface.co/{repo}/resolve/main/{remote}");
        let dst = local.split('/').fold(models.to_path_buf(), |p, part| p.join(part));
        if let Some(dir) = dst.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let part = dst.with_file_name(format!("{}.part", dst.file_name().unwrap_or_default().to_string_lossy()));
        let mut resp = agent.get(&url).call().map_err(|e| format!("{url}: {e}"))?;
        let mut body = resp.body_mut().with_config().limit(u64::MAX).reader();
        let mut file = std::fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
        let mut hash = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut got = 0u64;
        loop {
            let n = body.read(&mut buf).map_err(|e| format!("{url}: {e}"))?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n]).map_err(|e| format!("{}: {e}", part.display()))?;
            hash.update(&buf[..n]);
            got += n as u64;
            st.done += n as u64;
            progress(&st)?;
        }
        drop(file);
        let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if got != *size || hex != *sha {
            std::fs::remove_file(&part).ok();
            return Err(format!("{url}: checksum mismatch"));
        }
        std::fs::rename(&part, &dst).map_err(|e| format!("{}: {e}", dst.display()))?;
    }
    Ok(())
}
