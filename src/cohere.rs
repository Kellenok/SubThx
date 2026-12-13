//! Cohere Transcribe 2.0 (Nano / 2B) ONNX inference with GPU KV-cache IoBinding.
//!
//! Architecture:
//!   - 128-mel NeMo log-mel spectrogram (`[B, T, 128]` + bool mask `[B, T]`)
//!   - `encoder.fp16.onnx`: FastConformer encoder + projector + precomputed cross-attention K/V
//!     for all decoder layers (kept on GPU across the entire decode loop)
//!   - `decoder.fp16.onnx`: unified prefill + step GQA Transformer decoder with GPU-resident
//!     self-attention KV cache and on-GPU argmax (`next_token: [B] i64`)

use std::collections::{HashMap, HashSet};
use std::path::Path;

use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use ort::session::Session;
use ort::value::{DynValue, Tensor};
use serde::Deserialize;

use crate::asr::{Chunk, TimedWord};
use crate::mel::NemoMel;
use crate::vad::{session_opts, Device};

const RATE: usize = 16000;
/// Cohere ASR v2 max clip length is 35 s; keep sub-chunks <= 30 s for safety.
const MAX_CHUNK_SAMPLES: usize = 30 * RATE;
/// Upper bound on generated tokens per second of speech (prevents batch stalls).
const TOKENS_PER_SECOND: f64 = 12.0;
const MAX_TOKENS: usize = 256;

#[derive(Deserialize)]
struct CohereMeta {
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eos_token_id: i64,
    prompt_prefix: Vec<i64>,
    lang_ids: HashMap<String, i64>,
}

pub struct Cohere {
    enc: Session,
    dec: Session,
    mel: NemoMel,
    meta: CohereMeta,
    vocab: Vec<String>,
    special: HashSet<usize>,
    prompt: Vec<i64>,
    device: Device,
    /// Seconds spent in `[mel, encoder, decoder]`.
    pub profile: [f64; 3],
}

fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

fn load_tokenizer(path: &Path) -> Result<(Vec<String>, HashSet<usize>), String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw).map_err(err)?;
    let vocab_obj = val["model"]["vocab"].as_object().ok_or("tokenizer.json: missing model.vocab")?;
    let max_id = vocab_obj.values().filter_map(|v| v.as_u64()).max().unwrap_or(0) as usize;
    let mut vocab = vec![String::new(); max_id + 1];
    for (tok, id) in vocab_obj {
        if let Some(i) = id.as_u64() {
            vocab[i as usize] = tok.clone();
        }
    }
    let mut special = HashSet::new();
    if let Some(added) = val["added_tokens"].as_array() {
        for item in added {
            if item["special"].as_bool() == Some(true) {
                if let Some(i) = item["id"].as_u64() {
                    special.insert(i as usize);
                }
            }
        }
    }
    Ok((vocab, special))
}

impl Cohere {
    pub fn load(dir: &Path, models: &Path, device: Device, language: &str) -> Result<Self, String> {
        let meta_path = dir.join("cohere_config.json");
        let meta: CohereMeta = serde_json::from_str(
            &std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?,
        )
        .map_err(err)?;

        let (vocab, special) = load_tokenizer(&dir.join("tokenizer.json"))?;

        let lang_key = if meta.lang_ids.contains_key(language) { language } else { "ja" };
        let lang_id = *meta
            .lang_ids
            .get(lang_key)
            .ok_or_else(|| format!("cohere: unsupported language {language:?}"))?;
        let mut prompt = meta.prompt_prefix.clone();
        prompt.push(lang_id);

        let fb_path = if dir.join("nemo128_fbanks.npy").exists() {
            dir.join("nemo128_fbanks.npy")
        } else {
            models.join("nemo128_fbanks.npy")
        };
        let mel = NemoMel::load(&fb_path)?;

        let enc_path = dir.join("encoder.fp16.onnx");
        let dec_path = dir.join("decoder.fp16.onnx");
        if !enc_path.exists() || !dec_path.exists() {
            return Err(format!("{}: missing encoder.fp16.onnx or decoder.fp16.onnx", dir.display()));
        }

        let enc = session_opts(&enc_path, device, true, false)?;
        let dec = session_opts(&dec_path, device, false, true)?;

        Ok(Self {
            enc,
            dec,
            mel,
            meta,
            vocab,
            special,
            prompt,
            device,
            profile: [0.0; 3],
        })
    }

    pub fn set_language(&mut self, language: &str) -> Result<(), String> {
        let lang_id = *self
            .meta
            .lang_ids
            .get(language)
            .ok_or_else(|| format!("cohere: unsupported language {language:?}"))?;
        self.prompt = self.meta.prompt_prefix.clone();
        self.prompt.push(lang_id);
        Ok(())
    }

    fn device_mem(device: Device) -> Result<MemoryInfo<'static>, String> {
        let dev = match device {
            Device::Cuda => AllocationDevice::CUDA,
            Device::DirectMl => AllocationDevice::DIRECTML,
            Device::Cpu => AllocationDevice::CPU,
        };
        MemoryInfo::new(dev, 0, AllocatorType::Device, MemoryType::Default).map_err(err)
    }

    fn kv_names(&self, prefix: &str) -> Vec<String> {
        let mut out = Vec::with_capacity(2 * self.meta.num_layers);
        for i in 0..self.meta.num_layers {
            out.push(format!("{prefix}_k_{i}"));
            out.push(format!("{prefix}_v_{i}"));
        }
        out
    }

    fn decode_tokens(&self, ids: &[i64]) -> String {
        let mut out = String::new();
        let mut raw_bytes: Vec<u8> = Vec::new();
        let flush = |rb: &mut Vec<u8>, out: &mut String| {
            if !rb.is_empty() {
                out.push_str(&String::from_utf8_lossy(rb));
                rb.clear();
            }
        };
        for &id in ids {
            let idx = id as usize;
            if idx >= self.vocab.len() || self.special.contains(&idx) {
                continue;
            }
            let tok = &self.vocab[idx];
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    raw_bytes.push(b);
                    continue;
                }
            }
            flush(&mut raw_bytes, &mut out);
            if tok.starts_with("<|") && tok.ends_with("|>") {
                continue;
            }
            out.push_str(&tok.replace('\u{2581}', " "));
        }
        flush(&mut raw_bytes, &mut out);
        out.trim().to_string()
    }

    /// Transcribe `chunks` of `audio`, returning `(start_sample, end_sample, text)` per chunk.
    pub fn transcribe_with(
        &mut self,
        audio: &crate::audio::Pcm,
        chunks: &[Chunk],
        batch_size: usize,
        on_batch: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<Vec<(usize, usize, String)>, String> {
        // Split any chunk > 30 s into sub-chunks <= 30 s.
        let mut subs: Vec<Chunk> = Vec::with_capacity(chunks.len());
        let mut owners: Vec<usize> = Vec::with_capacity(chunks.len());
        for (ci, c) in chunks.iter().enumerate() {
            let mut s = c.start;
            while s < c.end {
                let e = (s + MAX_CHUNK_SAMPLES).min(c.end);
                subs.push(Chunk { start: s, end: e });
                owners.push(ci);
                s = e;
            }
        }

        let mut order: Vec<usize> = (0..subs.len()).collect();
        order.sort_by_key(|&i| subs[i].end - subs[i].start);

        let mut texts = vec![String::new(); subs.len()];
        let max_bs = (batch_size.max(1) * 2).min(128);
        // Budget padded audio per batch (~4s per batch_size unit): keeps peak VRAM flat
        // on long chunks while packing short 1-2s chunks up to 2x batch_size (<=128).
        let max_padded_samples = batch_size.max(1) * 4 * RATE;
        let mut done_chunks = 0usize;
        let mut seen_owner = vec![false; chunks.len()];

        let mut pos = 0usize;
        while pos < order.len() {
            let mut end = pos + 1;
            while end < order.len() && (end - pos) < max_bs {
                let longest = subs[order[end]].end.saturating_sub(subs[order[end]].start).max(RATE);
                let padded = longest.div_ceil(RATE) * RATE;
                if (end - pos + 1) * padded > max_padded_samples {
                    break;
                }
                end += 1;
            }
            let batch = &order[pos..end];
            pos = end;
            let batch_texts = self.run_batch(audio, &subs, batch)?;
            for (&si, txt) in batch.iter().zip(batch_texts) {
                texts[si] = txt;
                let oi = owners[si];
                if !seen_owner[oi] {
                    seen_owner[oi] = true;
                    done_chunks += 1;
                }
            }
            on_batch(done_chunks)?;
        }

        Ok(subs.into_iter().zip(texts).map(|(c, t)| (c.start, c.end, t)).collect())
    }

    /// Approximate word-level timestamps by distributing decoded tokens across each chunk.
    pub fn transcribe_words_with(
        &mut self,
        audio: &crate::audio::Pcm,
        chunks: &[Chunk],
        batch_size: usize,
        on_batch: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<Vec<TimedWord>, String> {
        let segs = self.transcribe_with(audio, chunks, batch_size, on_batch)?;
        let mut out = Vec::new();
        for (s, e, text) in segs {
            let chars: Vec<char> = text.chars().collect();
            if chars.is_empty() {
                continue;
            }
            let span = e.saturating_sub(s);
            let n = chars.len();
            // Group space-separated words for spaced scripts, per-char/token for unspaced
            if text.contains(' ') {
                let words: Vec<&str> = text.split_whitespace().collect();
                let total_c: usize = words.iter().map(|w| w.chars().count()).sum::<usize>().max(1);
                let mut acc = 0usize;
                for w in words {
                    let wc = w.chars().count();
                    let ws = s + span * acc / total_c;
                    acc += wc;
                    let we = s + span * acc / total_c;
                    out.push(TimedWord {
                        text: w.to_string(),
                        start_sample: ws,
                        end_sample: we.max(ws + 1),
                    });
                }
            } else {
                for (i, ch) in chars.into_iter().enumerate() {
                    let ws = s + span * i / n;
                    let we = s + span * (i + 1) / n;
                    out.push(TimedWord {
                        text: ch.to_string(),
                        start_sample: ws,
                        end_sample: we.max(ws + 1),
                    });
                }
            }
        }
        Ok(out)
    }

    fn run_batch(&mut self, audio: &crate::audio::Pcm, subs: &[Chunk], idx: &[usize]) -> Result<Vec<String>, String> {
        let b = idx.len();
        let dev = Self::device_mem(self.device)?;
        let cpu = MemoryInfo::new(AllocationDevice::CPU, 0, AllocatorType::Device, MemoryType::CPUOutput).map_err(err)?;

        // 1. Mel features [B, T_mel, 128] + mask [B, T_mel]
        let t0 = std::time::Instant::now();
        let owned: Vec<Vec<f32>> = idx
            .iter()
            .map(|&i| {
                let mut w = audio.range(subs[i].start, subs[i].end);
                if w.len() < 1600 {
                    w.resize(1600, 0.0);
                }
                w
            })
            .collect();
        let wavs: Vec<&[f32]> = owned.iter().map(|v| v.as_slice()).collect();
        let (feats, mask, t_mel) = self.mel.batch_bt(&wavs, 16000);
        self.profile[0] += t0.elapsed().as_secs_f64();

        // 2. Encoder -> enc_mask + cross_k/v kept on GPU
        let t0 = std::time::Instant::now();
        let feat_t = Tensor::from_array(([b, t_mel, 128], feats)).map_err(err)?;
        let mask_t = Tensor::from_array(([b, t_mel], mask)).map_err(err)?;
        let cross_names = self.kv_names("cross");
        let mut enc_bind = self.enc.create_binding().map_err(err)?;
        enc_bind.bind_input("input_features", &feat_t).map_err(err)?;
        enc_bind.bind_input("attention_mask", &mask_t).map_err(err)?;
        enc_bind.bind_output_to_device("enc_mask", &dev).map_err(err)?;
        for n in &cross_names {
            enc_bind.bind_output_to_device(n.as_str(), &dev).map_err(err)?;
        }
        let mut enc_outs = self.enc.run_binding(&enc_bind).map_err(err)?;
        enc_bind.synchronize_outputs().map_err(err)?;
        let enc_mask = enc_outs.remove("enc_mask").ok_or("cohere encoder: no enc_mask")?;
        let cross: Vec<DynValue> = cross_names
            .iter()
            .map(|n| enc_outs.remove(n.as_str()).ok_or("cohere encoder: missing cross cache"))
            .collect::<Result<_, _>>()?;
        drop(enc_outs);
        drop(enc_bind);
        self.profile[1] += t0.elapsed().as_secs_f64();

        // 3. Greedy autoregressive decoder loop with GPU-resident KV cache
        let t0 = std::time::Instant::now();
        let prompt_len = self.prompt.len();
        let prefill_ids: Vec<i64> = (0..b).flat_map(|_| self.prompt.iter().copied()).collect();
        let prefill_pos: Vec<i64> = (0..prompt_len as i64).collect();
        let (mut next_toks, mut self_kv) = self.decode_step(&prefill_ids, &prefill_pos, b, None, &enc_mask, &cross, &dev, &cpu, None)?;

        let limits: Vec<usize> = idx
            .iter()
            .map(|&i| {
                let dur = subs[i].end.saturating_sub(subs[i].start) as f64 / RATE as f64;
                ((TOKENS_PER_SECOND * dur) as usize + 16).min(MAX_TOKENS)
            })
            .collect();
        let longest = limits.iter().copied().max().unwrap_or(0);
        let mut seqs: Vec<Vec<i64>> = vec![Vec::new(); b];
        let mut finished = vec![false; b];
        let eos = self.meta.eos_token_id;

        for step in 0..longest {
            let mut step_ids = vec![eos; b];
            for k in 0..b {
                if finished[k] {
                    continue;
                }
                let tok = next_toks[k];
                if tok == eos {
                    finished[k] = true;
                    continue;
                }
                seqs[k].push(tok);
                if seqs[k].len() >= limits[k] || cut_loop(&mut seqs[k]) {
                    finished[k] = true;
                    continue;
                }
                step_ids[k] = tok;
            }
            if finished.iter().all(|&f| f) || step + 1 == longest {
                break;
            }
            let pos = [(prompt_len + step) as i64];
            (next_toks, self_kv) = self.decode_step(&step_ids, &pos, b, Some(&self_kv), &enc_mask, &cross, &dev, &cpu, None)?;
        }
        drop((self_kv, cross, enc_mask));
        self.profile[2] += t0.elapsed().as_secs_f64();

        Ok(seqs.iter().map(|s| self.decode_tokens(s)).collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_step(
        &mut self,
        ids: &[i64],
        pos: &[i64],
        b: usize,
        past: Option<&[DynValue]>,
        enc_mask: &DynValue,
        cross: &[DynValue],
        dev: &MemoryInfo<'static>,
        cpu: &MemoryInfo<'static>,
        opts: Option<&ort::session::RunOptions>,
    ) -> Result<(Vec<i64>, Vec<DynValue>), String> {
        let q_len = ids.len() / b;
        let ids_t = Tensor::from_array(([b, q_len], ids.to_vec())).map_err(err)?;
        let pos_t = Tensor::from_array(([1usize, q_len], pos.to_vec())).map_err(err)?;
        let empty: Vec<DynValue> = match past {
            Some(_) => Vec::new(),
            None => (0..2 * self.meta.num_layers)
                .map(|_| {
                    Tensor::from_array(([b, self.meta.num_kv_heads, 0, self.meta.head_dim], Vec::<half::f16>::new())).map(|t| t.into_dyn())
                })
                .collect::<Result<_, _>>()
                .map_err(err)?,
        };
        let past_slice = past.unwrap_or(&empty);
        let past_names = self.kv_names("past");
        let present_names = self.kv_names("present");
        let cross_names = self.kv_names("cross");

        let mut bind = self.dec.create_binding().map_err(err)?;
        bind.bind_input("input_ids", &ids_t).map_err(err)?;
        bind.bind_input("position_ids", &pos_t).map_err(err)?;
        bind.bind_input("enc_mask", enc_mask).map_err(err)?;
        for (n, kv) in past_names.iter().zip(past_slice) {
            bind.bind_input(n.as_str(), kv).map_err(err)?;
        }
        for (n, kv) in cross_names.iter().zip(cross) {
            bind.bind_input(n.as_str(), kv).map_err(err)?;
        }
        bind.bind_output_to_device("next_token", cpu).map_err(err)?;
        for n in &present_names {
            bind.bind_output_to_device(n.as_str(), dev).map_err(err)?;
        }
        let mut outs = match opts {
            Some(o) => self.dec.run_binding_with_options(&bind, o),
            None => self.dec.run_binding(&bind),
        }
        .map_err(err)?;
        let nt_val = outs.remove("next_token").ok_or("cohere decoder: no next_token")?;
        let (_, nt_slice) = nt_val.try_extract_tensor::<i64>().map_err(err)?;
        let next_toks = nt_slice.to_vec();
        let present = present_names
            .iter()
            .map(|n| outs.remove(n.as_str()).ok_or("cohere decoder: missing present cache"))
            .collect::<Result<_, _>>()?;
        Ok((next_toks, present))
    }
}

/// Detect and cut 3x repeating n-gram loops (n = 1..=24).
fn cut_loop(seq: &mut Vec<i64>) -> bool {
    let m = seq.len();
    for n in 1..=24 {
        if m >= 3 * n && seq[m - n..] == seq[m - 2 * n..m - n] && seq[m - 2 * n..m - n] == seq[m - 3 * n..m - 2 * n] {
            seq.truncate(m - 2 * n);
            return true;
        }
    }
    false
}
