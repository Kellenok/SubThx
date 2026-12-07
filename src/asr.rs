//! Parakeet-TDT (NeMo FastConformer + TDT) through ONNX Runtime, a port of
//! SubPlz `ParakeetModel.run_batched_asr` (length-bucketed batches, greedy
//! TDT decoding) and onnx_asr's token-to-text rules.

use crate::vad::Device;
use std::path::Path;

pub struct Parakeet {
    /// onnx_asr nemo80.onnx; only used when `mel` is None
    pre: Option<ort::session::Session>,
    mel: Option<crate::mel::NemoMel>,
    enc: ort::session::Session,
    dec: ort::session::Session,
    vocab: Vec<String>,
    blank: usize,
    /// decoder recurrent state dimensions [state_layers, B, state_width]
    /// (Parakeet LSTM: 2x640, Haas KDA: 2x20480)
    state_layers: usize,
    state_width: usize,
    /// SentencePiece model with <0xXX> byte-fallback pieces (e.g. Haas)
    byte_fallback: bool,
    max_tokens_per_step: i32,
    /// seconds spent in (preprocessor, encoder, decoder loop, decoder runs)
    pub profile: [f64; 4],
    /// the decoder returns token/duration ids (argmax in the graph,
    /// tools/slim_parakeet_v3.py) instead of all joint logits
    dec_argmax: bool,
}

/// Speech chunk in samples (16 kHz).
#[derive(Clone, Copy, Debug)]
pub struct Chunk {
    pub start: usize,
    pub end: usize,
}

/// A timed word produced by ASR.
#[derive(Clone, Debug, PartialEq)]
pub struct TimedWord {
    pub text: String,
    pub start_sample: usize,
    pub end_sample: usize,
}

#[derive(Clone, Copy, Debug)]
struct TokenEmission {
    id: usize,
    frame_start: i64,
    frame_end: i64,
}

fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

impl Parakeet {
    /// `dir` holds encoder-model.fp16.onnx, decoder_joint-model.fp16.onnx,
    /// vocab.txt; `preprocessor` is the NeMo mel filterbank (.npy, native
    /// features) or onnx_asr's nemo80.onnx (reference, CPU).
    pub fn load(dir: &Path, preprocessor: &Path, device: Device) -> Result<Parakeet, String> {
        Parakeet::load_with(
            dir,
            "encoder-model.fp16.onnx",
            "decoder_joint-model.fp16.onnx",
            preprocessor,
            device,
            device,
        )
    }

    /// [`Parakeet::load`] with explicit files: v3 exports ship fp16/int8/2-bit
    /// encoders and an fp32 decoder. `enc_device` lets an encoder that only
    /// runs on the CPU (2-bit Redux) sit next to a GPU decoder.
    pub fn load_with(
        dir: &Path,
        encoder: &str,
        decoder: &str,
        preprocessor: &Path,
        enc_device: Device,
        dec_device: Device,
    ) -> Result<Parakeet, String> {
        let (vocab, blank, byte_fallback) = if dir.join("vocab.txt").exists() {
            let vocab_src = std::fs::read_to_string(dir.join("vocab.txt")).map_err(err)?;
            let mut vocab = Vec::new();
            for line in vocab_src.lines() {
                let (tok, id) = line.rsplit_once(' ').ok_or("bad vocab line")?;
                let id: usize = id.parse().map_err(err)?;
                if vocab.len() <= id {
                    vocab.resize(id + 1, String::new());
                }
                vocab[id] = tok.replace('\u{2581}', " ");
            }
            let blank = vocab.iter().position(|t| t == "<blk>").ok_or("no <blk> in vocab")?;
            (vocab, blank, false)
        } else if dir.join("tokenizer.model").exists() {
            let mut vocab = load_spm_vocab(&dir.join("tokenizer.model"))?;
            let blank = vocab.len();
            vocab.push("<blk>".into());
            (vocab, blank, true)
        } else {
            return Err(format!("{}: neither vocab.txt nor tokenizer.model found", dir.display()));
        };
        let dec = crate::vad::session_with(&dir.join(decoder), dec_device, true)?;
        let dec_argmax = dec.outputs().iter().any(|o| o.name() == "token");
        let (state_layers, state_width) = dec
            .inputs()
            .iter()
            .find(|i| i.name() == "input_states_1")
            .and_then(|i| match i.dtype() {
                ort::value::ValueType::Tensor { shape, .. } if shape.len() == 3 => {
                    let l = if shape[0] > 0 { shape[0] as usize } else { 2 };
                    let w = if shape[2] > 0 { shape[2] as usize } else { 640 };
                    Some((l, w))
                }
                _ => None,
            })
            .unwrap_or((2, 640));
        Ok(Parakeet {
            pre: if preprocessor.extension().is_some_and(|e| e == "onnx") {
                Some(crate::vad::session(preprocessor, Device::Cpu)?)
            } else {
                None
            },
            mel: if preprocessor.extension().is_some_and(|e| e == "onnx") {
                None
            } else {
                Some(crate::mel::NemoMel::load(preprocessor)?)
            },
            enc: crate::vad::session_with(&dir.join(encoder), enc_device, true)?,
            dec,
            dec_argmax,
            vocab,
            blank,
            state_layers,
            state_width,
            byte_fallback,
            max_tokens_per_step: 10,
            profile: [0.0; 4],
        })
    }

    /// Transcribe `chunks` of `audio`; returns one text per chunk (input order).
    pub fn transcribe(&mut self, audio: &crate::audio::Pcm, chunks: &[Chunk], batch_size: usize) -> Result<Vec<String>, String> {
        self.transcribe_with(audio, chunks, batch_size, &mut |_| Ok(()))
    }

    /// [`Parakeet::transcribe`] calling `on_batch(chunks done)` after every
    /// batch; an error from it stops the run.
    pub fn transcribe_with(
        &mut self,
        audio: &crate::audio::Pcm,
        chunks: &[Chunk],
        batch_size: usize,
        on_batch: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<Vec<String>, String> {
        let mut done = 0;
        let mut order: Vec<usize> = (0..chunks.len()).collect();
        order.sort_by_key(|&i| chunks[i].end - chunks[i].start); // stable, like python sorted()
        let mut texts = vec![String::new(); chunks.len()];
        for batch in order.chunks(batch_size.max(1)) {
            let emissions = self.batch(audio, chunks, batch)?;
            for (&i, em) in batch.iter().zip(&emissions) {
                let ids: Vec<usize> = em.iter().map(|e| e.id).collect();
                texts[i] = self.detokenize(&ids);
            }
            done += batch.len();
            on_batch(done)?;
        }
        Ok(texts)
    }

    /// Transcribe `chunks` of `audio` returning word-level timestamps per chunk.
    pub fn transcribe_words_with(
        &mut self,
        audio: &crate::audio::Pcm,
        chunks: &[Chunk],
        batch_size: usize,
        on_batch: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<Vec<Vec<TimedWord>>, String> {
        let mut done = 0;
        let mut order: Vec<usize> = (0..chunks.len()).collect();
        order.sort_by_key(|&i| chunks[i].end - chunks[i].start);
        let mut words = vec![Vec::new(); chunks.len()];
        for batch in order.chunks(batch_size.max(1)) {
            let emissions = self.batch(audio, chunks, batch)?;
            for (&i, em) in batch.iter().zip(&emissions) {
                words[i] = tokens_to_words(&self.vocab, self.blank, &chunks[i], em);
            }
            done += batch.len();
            on_batch(done)?;
        }
        Ok(words)
    }

    /// Transcribe `chunks` of `audio` returning per-token frame timestamps per chunk.
    pub fn transcribe_tokens_with(
        &mut self,
        audio: &crate::audio::Pcm,
        chunks: &[Chunk],
        batch_size: usize,
        on_batch: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<Vec<Vec<TimedWord>>, String> {
        let mut done = 0;
        let mut order: Vec<usize> = (0..chunks.len()).collect();
        order.sort_by_key(|&i| chunks[i].end - chunks[i].start);
        let mut toks = vec![Vec::new(); chunks.len()];
        for batch in order.chunks(batch_size.max(1)) {
            let emissions = self.batch(audio, chunks, batch)?;
            for (&i, em) in batch.iter().zip(&emissions) {
                let c = &chunks[i];
                let clen = c.end.saturating_sub(c.start);
                let mut out = Vec::new();
                let mut raw_bytes: Vec<u8> = Vec::new();
                let mut byte_start: i64 = 0;
                let mut byte_end: i64 = 0;
                let flush_bytes = |rb: &mut Vec<u8>, bs: i64, be: i64, out: &mut Vec<TimedWord>| {
                    if !rb.is_empty() {
                        let s = String::from_utf8_lossy(rb).into_owned();
                        out.push(TimedWord {
                            text: s,
                            start_sample: c.start + (bs.max(0) as usize * FRAME_SAMPLES).min(clen),
                            end_sample: c.start + (be.max(bs + 1) as usize * FRAME_SAMPLES).min(clen),
                        });
                        rb.clear();
                    }
                };
                for e in em {
                    if e.id == self.blank || e.id >= self.vocab.len() {
                        continue;
                    }
                    let tok = &self.vocab[e.id];
                    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                        if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                            if raw_bytes.is_empty() {
                                byte_start = e.frame_start;
                            }
                            byte_end = e.frame_end;
                            raw_bytes.push(b);
                            continue;
                        }
                    }
                    flush_bytes(&mut raw_bytes, byte_start, byte_end, &mut out);
                    if tok.starts_with('<') && tok.ends_with('>') {
                        continue;
                    }
                    out.push(TimedWord {
                        text: tok.clone(),
                        start_sample: c.start + (e.frame_start.max(0) as usize * FRAME_SAMPLES).min(clen),
                        end_sample: c.start + (e.frame_end.max(e.frame_start + 1) as usize * FRAME_SAMPLES).min(clen),
                    });
                }
                flush_bytes(&mut raw_bytes, byte_start, byte_end, &mut out);
                toks[i] = out;
            }
            done += batch.len();
            on_batch(done)?;
        }
        Ok(toks)
    }

    fn batch(&mut self, audio: &crate::audio::Pcm, chunks: &[Chunk], idx: &[usize]) -> Result<Vec<Vec<TokenEmission>>, String> {
        let b = idx.len();
        let t0 = std::time::Instant::now();
        let (feats, flens, fshape) = if let Some(mel) = &self.mel {
            let owned: Vec<Vec<f32>> = idx.iter().map(|&i| audio.range(chunks[i].start, chunks[i].end)).collect();
            let wavs: Vec<&[f32]> = owned.iter().map(|v| &v[..]).collect();
            let pad = std::env::var("SUBTHX_PAD_SAMPLES").ok().and_then(|v| v.parse().ok()).unwrap_or(16000);
            let (f, l, t) = mel.batch(&wavs, pad);
            (f, l, vec![b, mel.n_mels(), t])
        } else {
            self.onnx_features(audio, chunks, idx)?
        };
        self.profile[0] += t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();

        // 2. encoder -> [B, 1024, T]
        let enc_out = self
            .enc
            .run(ort::inputs![
                "audio_signal" => ort::value::TensorRef::from_array_view((fshape.clone(), &feats[..])).map_err(err)?,
                "length" => ort::value::TensorRef::from_array_view(([b], &flens[..])).map_err(err)?
            ])
            .map_err(err)?;
        let (eshape, enc) = enc_out["outputs"].try_extract_tensor::<f32>().map_err(err)?;
        let (_, elens) = enc_out["encoded_lengths"].try_extract_tensor::<i64>().map_err(err)?;
        let (dim, t_max) = (eshape[1] as usize, eshape[2] as usize);
        let enc = enc.to_vec();
        let elens: Vec<i64> = elens.to_vec();
        drop(enc_out);
        self.profile[1] += t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();

        // 3. greedy TDT, all utterances in lockstep (SubPlz vectorised loop)
        let vocab_size = self.vocab.len();
        let (sl, sw) = (self.state_layers, self.state_width);
        let mut t_idx = vec![0i64; b];
        let mut state1 = vec![0f32; sl * b * sw];
        let mut state2 = vec![0f32; sl * b * sw];
        let mut last_token = vec![self.blank as i32; b];
        let target_length = vec![1i32; b];
        let mut emissions: Vec<Vec<TokenEmission>> = vec![Vec::new(); b];
        let mut emitted = vec![0i32; b];
        let max_steps = elens.iter().max().copied().unwrap_or(0) * 2 + 50;
        let mut steps = 0;
        let mut enc_slice = vec![0f32; b * dim];
        while (0..b).any(|k| t_idx[k] < elens[k]) {
            steps += 1;
            if steps > max_steps {
                break;
            }
            for k in 0..b {
                let t = t_idx[k].min(elens[k] - 1).max(0) as usize;
                let base = k * dim * t_max;
                for d in 0..dim {
                    enc_slice[k * dim + d] = enc[base + d * t_max + t];
                }
            }
            let td = std::time::Instant::now();
            let out = self
                .dec
                .run(ort::inputs![
                    "encoder_outputs" => ort::value::TensorRef::from_array_view(([b, dim, 1], &enc_slice[..])).map_err(err)?,
                    "targets" => ort::value::TensorRef::from_array_view(([b, 1], &last_token[..])).map_err(err)?,
                    "target_length" => ort::value::TensorRef::from_array_view(([b], &target_length[..])).map_err(err)?,
                    "input_states_1" => ort::value::TensorRef::from_array_view(([sl, b, sw], &state1[..])).map_err(err)?,
                    "input_states_2" => ort::value::TensorRef::from_array_view(([sl, b, sw], &state2[..])).map_err(err)?
                ])
                .map_err(err)?;
            self.profile[3] += td.elapsed().as_secs_f64();
            // (token, duration) per row
            let picks: Vec<(usize, i64)> = if self.dec_argmax {
                let (_, tk) = out["token"].try_extract_tensor::<i64>().map_err(err)?;
                let (_, du) = out["duration"].try_extract_tensor::<i64>().map_err(err)?;
                tk.iter().zip(du).map(|(&t, &d)| (t as usize, d)).collect()
            } else {
                let (oshape, logits) = out["outputs"].try_extract_tensor::<f32>().map_err(err)?;
                let width = oshape[3] as usize;
                (0..b)
                    .map(|k| {
                        let row = &logits[k * width..(k + 1) * width];
                        (argmax(&row[..vocab_size]), argmax(&row[vocab_size..]) as i64)
                    })
                    .collect()
            };
            let (_, s1) = out["output_states_1"].try_extract_tensor::<f32>().map_err(err)?;
            let (_, s2) = out["output_states_2"].try_extract_tensor::<f32>().map_err(err)?;
            for k in 0..b {
                if t_idx[k] >= elens[k] {
                    continue;
                }
                let (tok, dur) = picks[k];
                if tok != self.blank {
                    emissions[k].push(TokenEmission {
                        id: tok,
                        frame_start: t_idx[k],
                        frame_end: t_idx[k] + dur.max(1),
                    });
                    last_token[k] = tok as i32;
                    for l in 0..sl {
                        let o = (l * b + k) * sw;
                        state1[o..o + sw].copy_from_slice(&s1[o..o + sw]);
                        state2[o..o + sw].copy_from_slice(&s2[o..o + sw]);
                    }
                    emitted[k] += 1;
                }
                if dur > 0 {
                    t_idx[k] += dur;
                    emitted[k] = 0;
                } else if tok == self.blank || emitted[k] == self.max_tokens_per_step {
                    t_idx[k] += 1;
                    emitted[k] = 0;
                }
            }
        }
        self.profile[2] += t0.elapsed().as_secs_f64();
        Ok(emissions)
    }

    fn onnx_features(&mut self, audio: &crate::audio::Pcm, chunks: &[Chunk], idx: &[usize]) -> Result<(Vec<f32>, Vec<i64>, Vec<usize>), String> {
        let b = idx.len();
        let lens: Vec<i64> = idx.iter().map(|&i| (chunks[i].end - chunks[i].start) as i64).collect();
        let max_len = *lens.iter().max().unwrap() as usize;
        let mut wav = vec![0f32; b * max_len];
        for (k, &i) in idx.iter().enumerate() {
            let c = chunks[i];
            audio.copy_to(c.start, c.end, &mut wav[k * max_len..k * max_len + (c.end - c.start)]);
        }
        let pre = self.pre.as_mut().ok_or("no preprocessor")?;
        let pre_out = pre
            .run(ort::inputs![
                "waveforms" => ort::value::TensorRef::from_array_view(([b, max_len], &wav[..])).map_err(err)?,
                "waveforms_lens" => ort::value::TensorRef::from_array_view(([b], &lens[..])).map_err(err)?
            ])
            .map_err(err)?;
        let (fshape, feats) = pre_out["features"].try_extract_tensor::<f32>().map_err(err)?;
        let (_, flens) = pre_out["features_lens"].try_extract_tensor::<i64>().map_err(err)?;
        Ok((feats.to_vec(), flens.to_vec(), fshape.iter().map(|&d| d as usize).collect()))
    }

    /// onnx_asr `_decode_tokens` text, then SubPlz's `.strip()`.
    fn detokenize(&self, ids: &[usize]) -> String {
        if self.byte_fallback {
            let mut bytes = Vec::with_capacity(ids.len() * 3);
            for &id in ids {
                if id == self.blank || id >= self.vocab.len() {
                    continue;
                }
                let p = &self.vocab[id];
                if let Some(b) = parse_byte_token(p) {
                    bytes.push(b);
                } else if !(p.starts_with('<') && p.ends_with('>')) {
                    bytes.extend_from_slice(p.as_bytes());
                }
            }
            let s = String::from_utf8_lossy(&bytes);
            return crate::batch::py_strip(&s).to_string();
        }
        let joined: Vec<char> = ids.iter().flat_map(|&i| self.vocab[i].chars()).collect();
        // re.sub(r"\A\s|\s\B|(\s)\b", lambda m: " " if m.group(1) else "", s)
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        let mut out = String::with_capacity(joined.len() * 3);
        for (i, &c) in joined.iter().enumerate() {
            if c.is_whitespace() {
                let next_word = joined.get(i + 1).is_some_and(|&n| is_word(n));
                if i > 0 && next_word {
                    out.push(' ');
                }
            } else {
                out.push(c);
            }
        }
        crate::batch::py_strip(&out).to_string()
    }
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

/// Minimal SentencePiece protobuf reader: extracts field 1 (piece string) from
/// each repeated SentencePiece entry (field 1 of ModelProto).
fn load_spm_vocab(path: &Path) -> Result<Vec<String>, String> {
    fn varint(b: &[u8], i: &mut usize) -> Result<u64, String> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let &c = b.get(*i).ok_or("truncated varint in tokenizer.model")?;
            *i += 1;
            v |= ((c & 0x7f) as u64) << shift;
            if c & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err("varint too long in tokenizer.model".into())
    }
    fn fields(b: &[u8]) -> Result<Vec<(u64, &[u8])>, String> {
        let (mut i, mut out) = (0, Vec::new());
        while i < b.len() {
            let key = varint(b, &mut i)?;
            match key & 7 {
                0 => {
                    varint(b, &mut i)?;
                }
                1 => i = i.checked_add(8).filter(|&n| n <= b.len()).ok_or("truncated fixed64")?,
                5 => i = i.checked_add(4).filter(|&n| n <= b.len()).ok_or("truncated fixed32")?,
                2 => {
                    let n = varint(b, &mut i)? as usize;
                    let end = i.checked_add(n).filter(|&e| e <= b.len()).ok_or("truncated length-delimited field")?;
                    out.push((key >> 3, &b[i..end]));
                    i = end;
                }
                w => return Err(format!("unsupported protobuf wire type {w} in tokenizer.model")),
            }
        }
        Ok(out)
    }
    let bytes = std::fs::read(path).map_err(err)?;
    let mut vocab = Vec::new();
    for (field, msg) in fields(&bytes)? {
        if field == 1 {
            let piece = fields(msg)?.into_iter().find(|(f, _)| *f == 1).map(|(_, p)| p).unwrap_or(&[]);
            let s = String::from_utf8(piece.to_vec()).map_err(err)?;
            vocab.push(s.replace('\u{2581}', " "));
        }
    }
    if vocab.is_empty() {
        return Err(format!("{}: no pieces found", path.display()));
    }
    Ok(vocab)
}

/// np.argmax: first maximum
fn argmax(v: &[f32]) -> usize {
    let mut m = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[m] {
            m = i;
        }
    }
    m
}

/// FastConformer 8x subsampling at 10 ms mel hop = 80 ms (1280 samples at 16 kHz) per encoder frame.
const FRAME_SAMPLES: usize = 1280;

fn is_opening_punct(s: &str) -> bool {
    matches!(s.chars().next(), Some('(' | '[' | '{' | '«' | '„' | '“' | '‘' | '¿' | '¡' | '「' | '『' | '（' | '【' | '《' | '〈'))
}

/// Characters from scripts written without spaces between words (CJK, Kana, Thai, etc.).
fn is_unspaced_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF // Hiragana & Katakana
            | 0x31F0..=0x31FF // Katakana Phonetic Extensions
            | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xF900..=0xFAFF // CJK Compatibility Ideographs
            | 0xFF66..=0xFF9F // Halfwidth Katakana
            | 0x0E00..=0x0E7F // Thai
            | 0x0E80..=0x0EFF // Lao
            | 0x1000..=0x109F // Myanmar
            | 0x1780..=0x17FF // Khmer
            | 0x20000..=0x2EBEF // CJK Extensions B..F
    )
}

fn tokens_to_words(vocab: &[String], blank: usize, chunk: &Chunk, emissions: &[TokenEmission]) -> Vec<TimedWord> {
    // First resolve `<0xXX>` SentencePiece byte-fallback sequences into valid UTF-8 pieces.
    struct Piece {
        text: String,
        frame_start: i64,
        frame_end: i64,
    }
    let mut pieces: Vec<Piece> = Vec::with_capacity(emissions.len());
    let mut raw_bytes: Vec<u8> = Vec::new();
    let mut byte_start: i64 = 0;
    let mut byte_end: i64 = 0;
    let flush_bytes = |rb: &mut Vec<u8>, bs: i64, be: i64, out: &mut Vec<Piece>| {
        if !rb.is_empty() {
            out.push(Piece {
                text: String::from_utf8_lossy(rb).into_owned(),
                frame_start: bs,
                frame_end: be,
            });
            rb.clear();
        }
    };
    for em in emissions {
        if em.id == blank || em.id >= vocab.len() {
            continue;
        }
        let tok = &vocab[em.id];
        if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                if raw_bytes.is_empty() {
                    byte_start = em.frame_start;
                }
                byte_end = em.frame_end;
                raw_bytes.push(b);
                continue;
            }
        }
        flush_bytes(&mut raw_bytes, byte_start, byte_end, &mut pieces);
        if tok.starts_with('<') && tok.ends_with('>') {
            continue;
        }
        pieces.push(Piece {
            text: tok.clone(),
            frame_start: em.frame_start,
            frame_end: em.frame_end,
        });
    }
    flush_bytes(&mut raw_bytes, byte_start, byte_end, &mut pieces);

    let mut words: Vec<TimedWord> = Vec::new();
    let mut cur_text = String::new();
    let mut cur_start_frame: Option<i64> = None;
    let mut cur_end_frame: i64 = 0;
    let mut cur_unspaced = false;
    let chunk_len = chunk.end.saturating_sub(chunk.start);

    let flush = |cur_text: &mut String, cur_start_frame: &mut Option<i64>, cur_end_frame: i64, cur_unspaced: &mut bool, words: &mut Vec<TimedWord>| {
        let trimmed = crate::batch::py_strip(cur_text);
        if !trimmed.is_empty() {
            if let Some(st_frame) = *cur_start_frame {
                let mut start_s = chunk.start + (st_frame.max(0) as usize * FRAME_SAMPLES).min(chunk_len);
                let mut end_s = chunk.start + (cur_end_frame.max(st_frame + 1) as usize * FRAME_SAMPLES).min(chunk_len);
                if let Some(prev) = words.last() {
                    start_s = start_s.max(prev.end_sample);
                }
                if end_s <= start_s {
                    end_s = (start_s + FRAME_SAMPLES).min(chunk.end).max(start_s);
                }
                words.push(TimedWord {
                    text: trimmed.to_string(),
                    start_sample: start_s,
                    end_sample: end_s,
                });
            }
        }
        cur_text.clear();
        *cur_start_frame = None;
        *cur_unspaced = false;
    };

    for p in &pieces {
        let tok = &p.text;
        let starts_with_space = tok.starts_with(' ');
        let raw_content = if starts_with_space { &tok[1..] } else { tok.as_str() };
        if raw_content.is_empty() {
            flush(&mut cur_text, &mut cur_start_frame, cur_end_frame, &mut cur_unspaced, &mut words);
            continue;
        }
        let is_pure_punct = raw_content.chars().all(|c| !c.is_alphanumeric() && c != '_');
        let has_unspaced = raw_content.chars().any(is_unspaced_char);
        let starts_new_word = if is_pure_punct {
            starts_with_space && is_opening_punct(raw_content)
        } else {
            starts_with_space || has_unspaced || cur_unspaced
        };

        if starts_new_word {
            flush(&mut cur_text, &mut cur_start_frame, cur_end_frame, &mut cur_unspaced, &mut words);
            cur_text.push_str(raw_content);
            cur_start_frame = Some(p.frame_start);
            cur_end_frame = p.frame_end;
            cur_unspaced = has_unspaced;
        } else if cur_start_frame.is_none() {
            cur_text.push_str(raw_content);
            cur_start_frame = Some(p.frame_start);
            cur_end_frame = p.frame_end;
            cur_unspaced = has_unspaced;
        } else {
            cur_text.push_str(raw_content);
            cur_end_frame = cur_end_frame.max(p.frame_end);
            cur_unspaced |= has_unspaced;
        }
    }
    flush(&mut cur_text, &mut cur_start_frame, cur_end_frame, &mut cur_unspaced, &mut words);
    words
}

#[cfg(test)]
mod word_tests {
    use super::*;

    #[test]
    fn groups_subwords_and_punctuation() {
        let vocab: Vec<String> = ["<blk>", " Hel", "lo", ",", " (", "world", ")", "!"].iter().map(|s| s.to_string()).collect();
        let chunk = Chunk { start: 1600, end: 1600 + 20 * FRAME_SAMPLES };
        let em = vec![
            TokenEmission { id: 1, frame_start: 0, frame_end: 2 },
            TokenEmission { id: 2, frame_start: 2, frame_end: 4 },
            TokenEmission { id: 3, frame_start: 4, frame_end: 5 },
            TokenEmission { id: 4, frame_start: 6, frame_end: 7 },
            TokenEmission { id: 5, frame_start: 7, frame_end: 10 },
            TokenEmission { id: 6, frame_start: 10, frame_end: 11 },
            TokenEmission { id: 7, frame_start: 11, frame_end: 12 },
        ];
        let words = tokens_to_words(&vocab, 0, &chunk, &em);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "Hello,");
        assert_eq!(words[0].start_sample, 1600);
        assert_eq!(words[0].end_sample, 1600 + 5 * FRAME_SAMPLES);
        assert_eq!(words[1].text, "(world)!");
        assert_eq!(words[1].start_sample, 1600 + 6 * FRAME_SAMPLES);
        assert_eq!(words[1].end_sample, 1600 + 12 * FRAME_SAMPLES);
    }

    #[test]
    fn splits_japanese_tokens_and_attaches_punct() {
        let vocab: Vec<String> = ["<blk>", " 始", "まりました", "ね", "。"].iter().map(|s| s.to_string()).collect();
        let chunk = Chunk { start: 0, end: 20 * FRAME_SAMPLES };
        let em = vec![
            TokenEmission { id: 1, frame_start: 0, frame_end: 2 },
            TokenEmission { id: 2, frame_start: 2, frame_end: 5 },
            TokenEmission { id: 3, frame_start: 5, frame_end: 6 },
            TokenEmission { id: 4, frame_start: 6, frame_end: 7 },
        ];
        let words = tokens_to_words(&vocab, 0, &chunk, &em);
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, vec!["始", "まりました", "ね。"]);
    }
}
