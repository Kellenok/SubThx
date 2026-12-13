//! Kanaria (Parakeet-Inc/kanaria, 262M stateless RNN-T Zipformer/FastConformer)
//! through ONNX Runtime.
//!
//! Features: Kaldi 80-bin log-mel fbank (`samp_freq=16000`, `frame_length=25ms`,
//! `frame_shift=10ms`, `snip_edges=false`, `povey` window, `preemph=0.97`,
//! `remove_dc_offset=true`, `low_freq=20`, `high_freq=7600`, no CMVN).
//!
//! Decoder: stateless 2-token context initialized to `[-1, 0]` (`-1` = pad,
//! `0` = blank), `max_symbols_per_frame = 1`, 40 ms encoder frame stride.
//! On GPU devices, `decoder` + `joiner` run on CPU in parallel with the GPU
//! `encoder` (3-stage pipeline: CPU fbank -> GPU encoder -> CPU RNN-T decode),
//! hiding the entire decode loop behind the encoder.

use crate::asr::{Chunk, TimedWord};
use crate::vad::Device;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::path::Path;
use std::sync::Arc;

const SAMPLE_RATE: usize = 16000;
const WIN: usize = 400; // 25 ms
const SHIFT: usize = 160; // 10 ms
const NFFT: usize = 512;
const NBINS: usize = 80;
const PREEMPH: f32 = 0.97;
const MIN_FRAMES: usize = 9;
const MAX_SAMPLES: usize = 60 * SAMPLE_RATE; // 60 s encoder limit
const ENC_FRAME_SAMPLES: usize = 4 * SHIFT; // 40 ms = 640 samples

fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

/// Kaldi-compatible 80-bin log-mel fbank matching `kaldi_native_fbank`
/// (`snip_edges=false`, `povey`, `low_freq=20`, `high_freq=7600`).
pub struct KaldiFbank {
    window: Vec<f32>,
    /// per mel bin: (first fft bin, weights)
    banks: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn realfft::RealToComplex<f32>>,
}

impl Default for KaldiFbank {
    fn default() -> Self {
        Self::new()
    }
}

impl KaldiFbank {
    pub fn new() -> KaldiFbank {
        // povey window: hann(periodic=False)^0.85
        let window: Vec<f32> = (0..WIN)
            .map(|n| {
                let h = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (WIN - 1) as f64).cos();
                (h as f32).powf(0.85)
            })
            .collect();
        let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
        let mel_low = mel(20.0);
        let mel_high = mel(7600.0);
        let delta = (mel_high - mel_low) / (NBINS + 1) as f64;
        let fft_bin_width = SAMPLE_RATE as f32 / NFFT as f32;
        let fft_mel: Vec<f32> = (0..NFFT / 2)
            .map(|k| 1127.0f32 * (1.0f32 + fft_bin_width * k as f32 / 700.0f32).ln())
            .collect();
        let banks = (0..NBINS)
            .map(|b| {
                let left = (mel_low + b as f64 * delta) as f32;
                let center = (mel_low + (b + 1) as f64 * delta) as f32;
                let right = (mel_low + (b + 2) as f64 * delta) as f32;
                let w: Vec<f32> = fft_mel
                    .iter()
                    .map(|&m| {
                        let up = (m - left) / (center - left);
                        let down = (right - m) / (right - center);
                        up.min(down).max(0.0)
                    })
                    .collect();
                let first = w.iter().position(|&x| x > 0.0).unwrap_or(0);
                let last = w.iter().rposition(|&x| x > 0.0).unwrap_or(0);
                (first, w[first..=last].to_vec())
            })
            .collect();
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(NFFT);
        KaldiFbank { window, banks, fft }
    }

    #[inline]
    pub fn num_frames(n_samples: usize) -> usize {
        (n_samples + SHIFT / 2) / SHIFT
    }

    /// Compute `[frames, 80]` log-mel features for one utterance (`audio` in `[-1, 1]`).
    pub fn compute_one(&self, audio: &[f32], dst: &mut [f32]) {
        let n = audio.len();
        if n == 0 {
            return;
        }
        let n_i = n as isize;
        let frames = Self::num_frames(n);
        let mut buf = self.fft.make_input_vec();
        let mut spec = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = [0f32; NFFT / 2 + 1];
        let mut frame = [0f32; WIN];

        for f in 0..frames {
            // snip_edges = false: frame f centered at f * SHIFT + SHIFT / 2
            let start = (f as isize) * (SHIFT as isize) + (SHIFT as isize) / 2 - (WIN as isize) / 2;
            let mut sum = 0.0f32;
            for i in 0..WIN {
                let mut idx = start + i as isize;
                while idx < 0 || idx >= n_i {
                    if idx < 0 {
                        idx = -idx - 1;
                    } else {
                        idx = 2 * n_i - 1 - idx;
                    }
                }
                let v = audio[idx as usize];
                frame[i] = v;
                sum += v;
            }
            let mean = sum / WIN as f32;
            let mut prev = frame[0] - mean;
            buf[0] = (prev - PREEMPH * prev) * self.window[0];
            for i in 1..WIN {
                let cur = frame[i] - mean;
                buf[i] = (cur - PREEMPH * prev) * self.window[i];
                prev = cur;
            }
            buf[WIN..].fill(0.0);
            self.fft.process_with_scratch(&mut buf, &mut spec, &mut scratch).unwrap();
            for (p, c) in power.iter_mut().zip(spec.iter()) {
                *p = c.re * c.re + c.im * c.im;
            }
            let row = &mut dst[f * NBINS..(f + 1) * NBINS];
            for (b, (first, w)) in self.banks.iter().enumerate() {
                let e: f32 = w.iter().zip(&power[*first..]).map(|(a, b)| a * b).sum();
                row[b] = e.max(f32::EPSILON).ln();
            }
        }
    }

    /// Compute padded batch `[B, max_t, 80]` and frame lengths `[B]`.
    pub fn batch(&self, wavs: &[&[f32]]) -> (Vec<f32>, Vec<i64>, usize) {
        let lens: Vec<i64> = wavs.iter().map(|w| Self::num_frames(w.len()) as i64).collect();
        let max_t = lens.iter().copied().max().unwrap_or(0) as usize;
        let mut out = vec![0f32; wavs.len() * max_t * NBINS];
        if max_t > 0 {
            out.par_chunks_mut(max_t * NBINS)
                .zip(wavs.par_iter())
                .for_each(|(dst, w)| self.compute_one(w, dst));
        }
        (out, lens, max_t)
    }
}

pub struct Kanaria {
    fbank: KaldiFbank,
    enc: ort::session::Session,
    dec: ort::session::Session,
    join: ort::session::Session,
    join_argmax: bool,
    pipeline_gpu: bool,
    vocab: Vec<String>,
    /// seconds in (fbank, encoder, decode_loop)
    pub profile: [f64; 3],
}

/// Choose the Kanaria encoder file for `device`.
pub fn encoder_file(dir: &Path, device: Device) -> &'static str {
    let order: &[&str] = if device != Device::Cpu {
        &["encoder.fp16.onnx", "encoder.onnx", "encoder.q8.onnx"]
    } else {
        &["encoder.q8.onnx", "encoder.onnx", "encoder.fp16.onnx"]
    };
    for &f in order {
        if dir.join(f).exists() {
            return f;
        }
    }
    order[0]
}

/// Choose the Kanaria joiner file (`joiner.argmax.onnx` avoids copying `[B, 5238]` logits).
pub fn joiner_file(dir: &Path) -> &'static str {
    if dir.join("joiner.argmax.onnx").exists() {
        "joiner.argmax.onnx"
    } else {
        "joiner.onnx"
    }
}

fn decode_batch(
    dec: &mut ort::session::Session,
    join: &mut ort::session::Session,
    join_argmax: bool,
    vocab: &[String],
    chunks: &[Chunk],
    batch: &[usize],
    enc_data: &[f32],
    enc_lens: &[i64],
    t_max: usize,
    d_enc: usize,
    enc_t_buf: &mut Vec<f32>,
    emitted_bi: &mut Vec<usize>,
    emitted_ctx: &mut Vec<i64>,
) -> Result<Vec<(usize, Vec<TimedWord>)>, String> {
    let bsz = batch.len();
    let max_valid = enc_lens.iter().copied().max().unwrap_or(0).max(0) as usize;

    let mut ctx = vec![0i64; bsz * 2];
    for i in 0..bsz {
        ctx[i * 2] = -1;
        ctx[i * 2 + 1] = 0;
    }
    let dec_init = dec
        .run(ort::inputs![
            "y" => ort::value::TensorRef::from_array_view(([bsz, 2], &ctx[..])).map_err(err)?
        ])
        .map_err(err)?;
    let (_, dec_init_data) = dec_init["decoder_out"].try_extract_tensor::<f32>().map_err(err)?;
    let mut dec_out: Vec<f32> = dec_init_data.to_vec();
    drop(dec_init);

    let mut hyps: Vec<Vec<(usize, usize)>> = vec![Vec::new(); bsz];

    for t in 0..max_valid.min(t_max) {
        // Batch is sorted ascending by length, so active items form a suffix [first_act..bsz].
        let mut first_act = 0;
        while first_act < bsz && (t as i64) >= enc_lens[first_act] {
            first_act += 1;
        }
        if first_act >= bsz {
            break;
        }
        let n_act = bsz - first_act;
        enc_t_buf.clear();
        enc_t_buf.reserve(n_act * d_enc);
        for k in first_act..bsz {
            let off = (k * t_max + t) * d_enc;
            enc_t_buf.extend_from_slice(&enc_data[off..off + d_enc]);
        }
        let dec_slice = &dec_out[first_act * d_enc..bsz * d_enc];
        let j_outs = join
            .run(ort::inputs![
                "encoder_out" => ort::value::TensorRef::from_array_view(([n_act, d_enc], &enc_t_buf[..])).map_err(err)?,
                "decoder_out" => ort::value::TensorRef::from_array_view(([n_act, d_enc], dec_slice)).map_err(err)?
            ])
            .map_err(err)?;

        emitted_bi.clear();
        emitted_ctx.clear();
        if join_argmax {
            let (_, toks) = j_outs["token"].try_extract_tensor::<i64>().map_err(err)?;
            for (off, &tok_i) in toks.iter().enumerate() {
                if tok_i > 0 {
                    let k = first_act + off;
                    let tok = tok_i as usize;
                    hyps[k].push((tok, t));
                    ctx[k * 2] = ctx[k * 2 + 1];
                    ctx[k * 2 + 1] = tok_i;
                    emitted_bi.push(k);
                    emitted_ctx.push(ctx[k * 2]);
                    emitted_ctx.push(ctx[k * 2 + 1]);
                }
            }
        } else {
            let (l_shape, logits) = j_outs["logit"].try_extract_tensor::<f32>().map_err(err)?;
            let v = l_shape[1] as usize;
            for off in 0..n_act {
                let row = &logits[off * v..(off + 1) * v];
                let mut best_id = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for (idx, &val) in row.iter().enumerate() {
                    if val > best_val {
                        best_val = val;
                        best_id = idx;
                    }
                }
                if best_id > 0 {
                    let k = first_act + off;
                    hyps[k].push((best_id, t));
                    ctx[k * 2] = ctx[k * 2 + 1];
                    ctx[k * 2 + 1] = best_id as i64;
                    emitted_bi.push(k);
                    emitted_ctx.push(ctx[k * 2]);
                    emitted_ctx.push(ctx[k * 2 + 1]);
                }
            }
        }
        drop(j_outs);

        if !emitted_bi.is_empty() {
            let n_em = emitted_bi.len();
            let d_outs = dec
                .run(ort::inputs![
                    "y" => ort::value::TensorRef::from_array_view(([n_em, 2], &emitted_ctx[..])).map_err(err)?
                ])
                .map_err(err)?;
            let (_, upd) = d_outs["decoder_out"].try_extract_tensor::<f32>().map_err(err)?;
            for (j, &k) in emitted_bi.iter().enumerate() {
                dec_out[k * d_enc..(k + 1) * d_enc].copy_from_slice(&upd[j * d_enc..(j + 1) * d_enc]);
            }
        }
    }

    let mut out = Vec::with_capacity(bsz);
    for (k, &chunk_idx) in batch.iter().enumerate() {
        let c = chunks[chunk_idx];
        let em = &hyps[k];
        let mut words = Vec::with_capacity(em.len());
        for (idx, &(tok_id, frame_t)) in em.iter().enumerate() {
            let raw = vocab.get(tok_id).map(|s| s.as_str()).unwrap_or("");
            let text = raw.replace('\u{2581}', " ");
            if text.is_empty() {
                continue;
            }
            let s = (c.start + frame_t * ENC_FRAME_SAMPLES).min(c.end);
            let next_frame = em.get(idx + 1).map(|&(_, nf)| nf).unwrap_or(frame_t + 1);
            let e = (c.start + next_frame.max(frame_t + 1) * ENC_FRAME_SAMPLES).min(c.end).max(s);
            words.push(TimedWord {
                text,
                start_sample: s,
                end_sample: e,
            });
        }
        out.push((chunk_idx, words));
    }
    Ok(out)
}

impl Kanaria {
    pub fn load(dir: &Path, device: Device) -> Result<Kanaria, String> {
        let tok_src = std::fs::read_to_string(dir.join("tokens.txt")).map_err(err)?;
        let mut vocab = Vec::new();
        for line in tok_src.lines() {
            if line.is_empty() {
                continue;
            }
            let (tok, id) = line.rsplit_once(' ').ok_or("bad tokens.txt line")?;
            let id: usize = id.parse().map_err(err)?;
            if vocab.len() <= id {
                vocab.resize(id + 1, String::new());
            }
            vocab[id] = tok.to_string();
        }
        let enc_name = encoder_file(dir, device);
        let join_name = joiner_file(dir);
        let pipeline_gpu = device != Device::Cpu;
        // On GPU devices, run tiny stateless decoder + joiner on CPU so they
        // overlap in parallel with the next batch's GPU encoder run.
        let enc = crate::vad::session_with(&dir.join(enc_name), device, true)?;
        let dec = crate::vad::session_with(&dir.join("decoder.onnx"), Device::Cpu, false)?;
        let join = crate::vad::session_with(&dir.join(join_name), Device::Cpu, false)?;
        let join_argmax = join.outputs().iter().any(|o| o.name() == "token");
        Ok(Kanaria {
            fbank: KaldiFbank::new(),
            enc,
            dec,
            join,
            join_argmax,
            pipeline_gpu,
            vocab,
            profile: [0.0; 3],
        })
    }

    pub fn transcribe(&mut self, audio: &crate::audio::Pcm, chunks: &[Chunk], batch_size: usize) -> Result<Vec<String>, String> {
        self.transcribe_with(audio, chunks, batch_size, &mut |_| Ok(()))
    }

    pub fn transcribe_with(
        &mut self,
        audio: &crate::audio::Pcm,
        chunks: &[Chunk],
        batch_size: usize,
        on_batch: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<Vec<String>, String> {
        let per_chunk = self.transcribe_tokens_with(audio, chunks, batch_size, on_batch)?;
        Ok(per_chunk
            .into_iter()
            .map(|toks| {
                let mut s = String::new();
                for t in toks {
                    s.push_str(&t.text);
                }
                s.trim().to_string()
            })
            .collect())
    }

    /// Transcribe `chunks` returning per-chunk token-level [`TimedWord`]s
    /// (40 ms encoder frame resolution, for `ja-punct` and `--word-timestamps`).
    pub fn transcribe_tokens_with(
        &mut self,
        audio: &crate::audio::Pcm,
        chunks: &[Chunk],
        batch_size: usize,
        on_batch: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<Vec<Vec<TimedWord>>, String> {
        let mut done = 0usize;
        let mut results: Vec<Vec<TimedWord>> = vec![Vec::new(); chunks.len()];

        // Filter out chunks too short for Kanaria's 4x subsampling (< 9 frames)
        let mut order: Vec<usize> = (0..chunks.len())
            .filter(|&i| KaldiFbank::num_frames((chunks[i].end - chunks[i].start).min(MAX_SAMPLES)) >= MIN_FRAMES)
            .collect();
        done += chunks.len() - order.len();
        order.sort_by_key(|&i| chunks[i].end - chunks[i].start);
        let batches: Vec<&[usize]> = order.chunks(batch_size.max(1)).collect();

        let Kanaria {
            fbank,
            enc,
            dec,
            join,
            join_argmax,
            pipeline_gpu,
            vocab,
            profile,
        } = self;
        let fbank = &*fbank;
        let vocab = &*vocab;
        let join_argmax = *join_argmax;
        let pipeline_gpu = *pipeline_gpu;
        let batches_ref = &batches;

        std::thread::scope(|scope| -> Result<(), String> {
            let (tx_fb, rx_fb) = std::sync::mpsc::sync_channel::<(usize, Vec<f32>, Vec<i64>, usize, f64)>(2);
            scope.spawn(move || {
                for (bi, batch) in batches_ref.iter().enumerate() {
                    let t0 = std::time::Instant::now();
                    let owned: Vec<Vec<f32>> = batch
                        .iter()
                        .map(|&i| {
                            let end = chunks[i].end.min(chunks[i].start + MAX_SAMPLES);
                            audio.range(chunks[i].start, end)
                        })
                        .collect();
                    let wavs: Vec<&[f32]> = owned.iter().map(|v| &v[..]).collect();
                    let (feats, lens, max_t) = fbank.batch(&wavs);
                    if tx_fb.send((bi, feats, lens, max_t, t0.elapsed().as_secs_f64())).is_err() {
                        return;
                    }
                }
            });

            let mut enc_t_buf: Vec<f32> = Vec::new();
            let mut emitted_bi: Vec<usize> = Vec::new();
            let mut emitted_ctx: Vec<i64> = Vec::new();

            if pipeline_gpu {
                // 3-stage pipeline: CPU fbank -> GPU encoder thread -> CPU decode on this thread
                type EncMsg = Result<(usize, Vec<f32>, Vec<i64>, usize, usize, f64, f64), String>;
                let (tx_enc, rx_enc) = std::sync::mpsc::sync_channel::<EncMsg>(2);
                scope.spawn(move || {
                    for (bi, feats, lens, max_t, fb_s) in rx_fb {
                        let bsz = batches_ref[bi].len();
                        let t_enc = std::time::Instant::now();
                        let msg = (|| -> Result<(usize, Vec<f32>, Vec<i64>, usize, usize, f64, f64), String> {
                            let enc_outs = enc
                                .run(ort::inputs![
                                    "x" => ort::value::TensorRef::from_array_view(([bsz, max_t, NBINS], &feats[..])).map_err(err)?,
                                    "x_lens" => ort::value::TensorRef::from_array_view(([bsz], &lens[..])).map_err(err)?
                                ])
                                .map_err(err)?;
                            let (enc_shape, enc_data) = enc_outs["encoder_out"].try_extract_tensor::<f32>().map_err(err)?;
                            let (_, enc_lens) = enc_outs["encoder_out_lens"].try_extract_tensor::<i64>().map_err(err)?;
                            let t_max = enc_shape[1] as usize;
                            let d_enc = enc_shape[2] as usize;
                            let enc_vec = enc_data.to_vec();
                            let lens_vec = enc_lens.to_vec();
                            Ok((bi, enc_vec, lens_vec, t_max, d_enc, fb_s, t_enc.elapsed().as_secs_f64()))
                        })();
                        let failed = msg.is_err();
                        if tx_enc.send(msg).is_err() || failed {
                            return;
                        }
                    }
                });

                for msg in rx_enc {
                    let (bi, enc_data, enc_lens, t_max, d_enc, fb_s, enc_s) = msg?;
                    profile[0] += fb_s;
                    profile[1] += enc_s;
                    let batch = batches_ref[bi];
                    let t_dec = std::time::Instant::now();
                    let pairs = decode_batch(
                        dec,
                        join,
                        join_argmax,
                        vocab,
                        chunks,
                        batch,
                        &enc_data,
                        &enc_lens,
                        t_max,
                        d_enc,
                        &mut enc_t_buf,
                        &mut emitted_bi,
                        &mut emitted_ctx,
                    )?;
                    profile[2] += t_dec.elapsed().as_secs_f64();
                    for (chunk_idx, words) in pairs {
                        results[chunk_idx] = words;
                    }
                    done += batch.len();
                    on_batch(done)?;
                }
            } else {
                // CPU device: run encoder and decode sequentially so they don't compete for CPU cores
                for (bi, feats, lens, max_t, fb_s) in rx_fb {
                    profile[0] += fb_s;
                    let batch = batches_ref[bi];
                    let bsz = batch.len();
                    let t_enc = std::time::Instant::now();
                    let enc_outs = enc
                        .run(ort::inputs![
                            "x" => ort::value::TensorRef::from_array_view(([bsz, max_t, NBINS], &feats[..])).map_err(err)?,
                            "x_lens" => ort::value::TensorRef::from_array_view(([bsz], &lens[..])).map_err(err)?
                        ])
                        .map_err(err)?;
                    let (enc_shape, enc_data) = enc_outs["encoder_out"].try_extract_tensor::<f32>().map_err(err)?;
                    let (_, enc_lens) = enc_outs["encoder_out_lens"].try_extract_tensor::<i64>().map_err(err)?;
                    let t_max = enc_shape[1] as usize;
                    let d_enc = enc_shape[2] as usize;
                    profile[1] += t_enc.elapsed().as_secs_f64();

                    let t_dec = std::time::Instant::now();
                    let pairs = decode_batch(
                        dec,
                        join,
                        join_argmax,
                        vocab,
                        chunks,
                        batch,
                        enc_data,
                        enc_lens,
                        t_max,
                        d_enc,
                        &mut enc_t_buf,
                        &mut emitted_bi,
                        &mut emitted_ctx,
                    )?;
                    drop(enc_outs);
                    profile[2] += t_dec.elapsed().as_secs_f64();
                    for (chunk_idx, words) in pairs {
                        results[chunk_idx] = words;
                    }
                    done += bsz;
                    on_batch(done)?;
                }
            }
            Ok(())
        })?;

        if std::env::var("SUBTHX_PROFILE").as_deref() == Ok("1") {
            eprintln!(
                "  kanaria profile: fbank {:.3}s, encoder {:.3}s, decode_loop {:.3}s",
                self.profile[0], self.profile[1], self.profile[2]
            );
        }

        Ok(results)
    }
}
