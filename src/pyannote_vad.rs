//! Pyannote speaker-aware VAD (`segmentation-3.0` / `community-1`) split into
//! constant-folded `sincnet(.fp16).onnx` (mini-batched for low VRAM) and
//! `bilstm(.fp16).onnx` (large-batched for high GPU throughput).
//!
//! Splits speech segments both on silence and on speaker changes (S_a -> S_b),
//! with asymmetric edge padding (-0.25s / +0.15s) that preserves speaker cut
//! boundaries. Runs on CPU when `device == DirectMl` to avoid DirectML BiLSTM
//! driver issues (still ~1600x on CPU).

use crate::asr::Chunk;
use crate::audio::Pcm;
use crate::vad::{session_with, Device};
use std::path::Path;

/// Powerset class -> active speakers bitmask (0=silence, 1=S1, 2=S2, 4=S3, overlaps=OR).
const CLASS_MASK: [u8; 7] = [0, 1, 2, 4, 3, 5, 6];
pub const WIN_SAMPLES: usize = 160_000; // 10.0s at 16 kHz
pub const STEP_SAMPLES: usize = 144_000; // 9.0s (1.0s overlap)
/// Windows per streaming block (~9.6 min, divisible by sinc_batch 8/16/32).
pub const STREAM_BLOCK_WINS: usize = 64;
const SINCNET_OUT_NAME: &str = "/sincnet/LeakyRelu_2_output_0";

pub struct PyannoteVad {
    sincnet: ort::session::Session,
    bilstm: ort::session::Session,
    sinc_batch: usize,
    lstm_batch: usize,
}

impl PyannoteVad {
    /// Returns true if `dir` (`<models>/pyannote-vad`) has the required ONNX files.
    pub fn exists(models_dir: &Path) -> bool {
        let dir = models_dir.join("pyannote-vad");
        (dir.join("sincnet.onnx").exists() && dir.join("bilstm.onnx").exists())
            || (dir.join("sincnet.fp16.onnx").exists() && dir.join("bilstm.fp16.onnx").exists())
    }

    pub fn load(models_dir: &Path, device: Device) -> Result<PyannoteVad, String> {
        let dir = models_dir.join("pyannote-vad");
        // DirectML BiLSTM kernels are unreliable on some drivers; CPU is ~1600x anyway.
        let run_dev = if device == Device::Cuda { Device::Cuda } else { Device::Cpu };
        let use_fp16 = run_dev == Device::Cuda && dir.join("sincnet.fp16.onnx").exists() && dir.join("bilstm.fp16.onnx").exists();
        let sinc_path = dir.join(if use_fp16 { "sincnet.fp16.onnx" } else { "sincnet.onnx" });
        let lstm_path = dir.join(if use_fp16 { "bilstm.fp16.onnx" } else { "bilstm.onnx" });

        let sincnet = session_with(&sinc_path, run_dev, true)?;
        let bilstm = session_with(&lstm_path, run_dev, true)?;

        let (sinc_batch, lstm_batch) = if run_dev == Device::Cuda {
            let free_mib = crate::sysmem::free_vram(true).unwrap_or(4096 << 20) >> 20;
            if free_mib >= 7500 {
                (32, 400)
            } else if free_mib >= 4000 {
                (16, 200)
            } else if free_mib >= 2200 {
                (16, 100)
            } else {
                (8, 64)
            }
        } else {
            (16, 32)
        };

        Ok(PyannoteVad {
            sincnet,
            bilstm,
            sinc_batch,
            lstm_batch,
        })
    }

    /// Segment `wav` (16 kHz mono PCM) into speech chunks split on silence and speaker changes.
    pub fn segment(&mut self, wav: &Pcm) -> Result<Vec<Chunk>, String> {
        let total_samp = wav.len();
        if total_samp < 800 {
            return Ok(Vec::new());
        }

        let mut starts = Vec::new();
        let mut st = 0usize;
        while st < total_samp {
            starts.push(st);
            if st + WIN_SAMPLES >= total_samp {
                break;
            }
            st += STEP_SAMPLES;
        }
        let (windows, f_step) = self.infer_windows(wav, &starts)?;
        if windows.is_empty() || f_step <= 0.0 {
            return Ok(Vec::new());
        }
        Ok(Self::stitch_windows(&windows, f_step, total_samp, true))
    }

    /// Run SincNet + BiLSTM on the given window start sample offsets (each window
    /// covers `s0 .. min(s0 + WIN_SAMPLES, wav.len())`). Independent per window, so
    /// streaming block-by-block produces identical logits to whole-file inference.
    pub fn infer_windows(&mut self, wav: &Pcm, starts: &[usize]) -> Result<(Vec<(f64, Vec<u8>)>, f64), String> {
        let n_win = starts.len();
        if n_win == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let total_samp = wav.len();

        // Stage 1: SincNet in small mini-batches -> [n_win, 60, T_frames]
        let mut sinc_buf = vec![0f32; self.sinc_batch.min(n_win) * WIN_SAMPLES];
        let mut feat_c = 0usize;
        let mut feat_t = 0usize;
        let mut all_feats: Vec<f32> = Vec::new();

        for chunk_starts in starts.chunks(self.sinc_batch) {
            let b = chunk_starts.len();
            sinc_buf[..b * WIN_SAMPLES].fill(0.0);
            for (bi, &s0) in chunk_starts.iter().enumerate() {
                let s1 = (s0 + WIN_SAMPLES).min(total_samp);
                let seg = wav.range(s0, s1);
                sinc_buf[bi * WIN_SAMPLES..bi * WIN_SAMPLES + seg.len()].copy_from_slice(&seg);
            }
            let out = self
                .sincnet
                .run(ort::inputs![
                    "input_values" => ort::value::TensorRef::from_array_view(([b, 1, WIN_SAMPLES], &sinc_buf[..b * WIN_SAMPLES])).map_err(|e| e.to_string())?
                ])
                .map_err(|e| e.to_string())?;
            let (shape, data) = out[SINCNET_OUT_NAME].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            if feat_c == 0 {
                feat_c = shape[1] as usize;
                feat_t = shape[2] as usize;
                all_feats.reserve(n_win * feat_c * feat_t);
            }
            all_feats.extend_from_slice(data);
        }

        if feat_t == 0 {
            return Ok((Vec::new(), 0.0));
        }

        // Stage 2: BiLSTM + Linear in large batches -> per-window powerset classes
        let thresh = 0.35f32;
        let feat_stride = feat_c * feat_t;
        let mut f_step = 10.0 / feat_t as f64;
        let mut windows: Vec<(f64, Vec<u8>)> = Vec::with_capacity(n_win);

        let mut wi_base = 0usize;
        while wi_base < n_win {
            let b = self.lstm_batch.min(n_win - wi_base);
            let slice = &all_feats[wi_base * feat_stride..(wi_base + b) * feat_stride];
            let out = self
                .bilstm
                .run(ort::inputs![
                    SINCNET_OUT_NAME => ort::value::TensorRef::from_array_view(([b, feat_c, feat_t], slice)).map_err(|e| e.to_string())?
                ])
                .map_err(|e| e.to_string())?;
            let (shape, logits) = out["logits"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let nf = shape[1] as usize;
            f_step = 10.0 / nf as f64;
            for bi in 0..b {
                let s0 = starts[wi_base + bi];
                let mut cls = Vec::with_capacity(nf);
                for f in 0..nf {
                    let row = &logits[(bi * nf + f) * 7..(bi * nf + f + 1) * 7];
                    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    let mut ex = [0.0f32; 7];
                    for k in 0..7 {
                        ex[k] = (row[k] - mx).exp();
                        sum += ex[k];
                    }
                    if 1.0 - ex[0] / sum >= thresh {
                        let mut best = 1usize;
                        for k in 2..7 {
                            if ex[k] > ex[best] {
                                best = k;
                            }
                        }
                        cls.push(best as u8);
                    } else {
                        cls.push(0);
                    }
                }
                windows.push((s0 as f64 / 16000.0, cls));
            }
            wi_base += b;
        }
        Ok((windows, f_step))
    }

    /// Stage 3: Stitch center `[0.5s .. 9.5s]` of each 10s window, bridge short
    /// same-speaker silences, split on silence or confirmed speaker changes (`>= 0.50s`),
    /// and apply asymmetric padding (`-0.25s / +0.15s`).
    ///
    /// When `is_final` is false, the last window is also capped at `9.5s` so every
    /// chunk ending at `<= (last_window_start + 8.5s) * 16000` is identical to the
    /// whole-file output.
    pub fn stitch_windows(windows: &[(f64, Vec<u8>)], f_step: f64, total_samp: usize, is_final: bool) -> Vec<Chunk> {
        if windows.is_empty() || f_step <= 0.0 || total_samp < 800 {
            return Vec::new();
        }
        let min_turn_s = 0.50;
        let bridge_same_s = 0.35;
        let min_dur = 0.15;
        let max_dur = 8.0;
        let pad_l = 0.25;
        let pad_r = 0.15;

        let n_frames = ((windows.last().map(|w| w.0).unwrap_or(0.0) + 10.0) / f_step).round() as usize + 2;
        let mut speech = vec![0u8; n_frames];
        let mut change = vec![0u8; n_frames];
        let min_run = (min_turn_s / f_step).round() as usize;
        let bridge_f = (bridge_same_s / f_step).round() as usize;
        let lo_f_mid = (0.5 / f_step).round() as usize;
        let hi_f_mid = (9.5 / f_step).round() as usize;

        for (wi, (ws, cls)) in windows.iter().enumerate() {
            let mut sm = cls.clone();
            let mut k = 0;
            while k < sm.len() {
                let mut j = k + 1;
                while j < sm.len() && sm[j] == sm[k] {
                    j += 1;
                }
                if sm[k] != 0 && (j - k) < min_run && k > 0 && sm[k - 1] != 0 {
                    let prev = sm[k - 1];
                    sm[k..j].fill(prev);
                }
                k = j;
            }
            let lo_f = if wi == 0 { 0 } else { lo_f_mid };
            let hi_f = if is_final && wi + 1 == windows.len() {
                sm.len()
            } else {
                hi_f_mid.min(sm.len())
            };
            let mut last_m = 0u8;
            let mut last_f: isize = -9999;
            for lf in lo_f..hi_f {
                let gf = ((*ws + lf as f64 * f_step) / f_step).round() as usize;
                if gf >= n_frames {
                    break;
                }
                let m = CLASS_MASK[sm[lf] as usize];
                if m != 0 {
                    speech[gf] = 1;
                    // Track only solo speakers (1, 2, 4) so S_a -> overlap -> S_b still triggers a speaker cut.
                    if matches!(m, 1 | 2 | 4) {
                        if last_m != 0 && m != last_m {
                            change[gf] = 1;
                        }
                        last_m = m;
                    }
                    last_f = lf as isize;
                } else if (lf as isize - last_f) > bridge_f as isize {
                    last_m = 0;
                }
            }
        }

        let mut i = 0;
        while i < n_frames {
            if speech[i] == 0 {
                let mut j = i;
                while j < n_frames && speech[j] == 0 {
                    j += 1;
                }
                if i > 0 && j < n_frames && (j - i) < bridge_f && change[j] == 0 {
                    speech[i..j].fill(1);
                }
                i = j;
            } else {
                i += 1;
            }
        }

        let mut raw: Vec<(f64, f64)> = Vec::new();
        let mut in_s = false;
        let mut seg_s = 0usize;
        for f in 0..n_frames {
            if speech[f] == 1 {
                if !in_s {
                    in_s = true;
                    seg_s = f;
                } else if (change[f] > 0 && (f - seg_s) as f64 * f_step >= min_turn_s) || (f - seg_s) as f64 * f_step >= max_dur {
                    raw.push((seg_s as f64 * f_step, f as f64 * f_step));
                    seg_s = f;
                }
            } else if in_s {
                if (f - seg_s) as f64 * f_step >= min_dur {
                    raw.push((seg_s as f64 * f_step, f as f64 * f_step));
                }
                in_s = false;
            }
        }
        if in_s && (n_frames - seg_s) as f64 * f_step >= min_dur {
            raw.push((seg_s as f64 * f_step, n_frames as f64 * f_step));
        }

        let dur_s = total_samp as f64 / 16000.0;
        let mut padded: Vec<(f64, f64)> = Vec::with_capacity(raw.len());
        for (a, b) in raw {
            let mut s = (a - pad_l).max(0.0);
            let e = (b + pad_r).min(dur_s);
            if let Some(last) = padded.last_mut() {
                if s < last.1 {
                    let mid = 0.5 * (last.1 + s);
                    last.1 = mid;
                    s = mid;
                }
            }
            padded.push((s, e));
        }

        padded
            .into_iter()
            .map(|(s, e)| Chunk {
                start: ((s * 16000.0) as usize).min(total_samp),
                end: ((e * 16000.0) as usize).min(total_samp),
            })
            .filter(|c| c.end > c.start + 800)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_stitch_matches_full() {
        // Synthetic 30 windows (271s) with random speaker classes & silences
        let f_step = 10.0 / 589.0;
        let nf = 589usize;
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut windows = Vec::new();
        for wi in 0..30usize {
            let mut cls = Vec::with_capacity(nf);
            while cls.len() < nf {
                let len = (1 + rnd() % 80) as usize;
                let c = (rnd() % 7) as u8;
                for _ in 0..len.min(nf - cls.len()) {
                    cls.push(c);
                }
            }
            windows.push(((wi * STEP_SAMPLES) as f64 / 16000.0, cls));
        }
        let total_samp = (29 * STEP_SAMPLES) + WIN_SAMPLES;
        let full = PyannoteVad::stitch_windows(&windows, f_step, total_samp, true);

        let mut emitted: Vec<Chunk> = Vec::new();
        for k in (4..windows.len()).step_by(3) {
            let ready = ((k - 1) * STEP_SAMPLES) + WIN_SAMPLES;
            let partial = PyannoteVad::stitch_windows(&windows[..k], f_step, ready, false);
            let safe_end = (((windows[k - 1].0 + 8.5).max(0.0)) * 16000.0) as usize;
            let newly: Vec<Chunk> = partial
                .into_iter()
                .skip(emitted.len())
                .take_while(|c| c.end <= safe_end)
                .collect();
            emitted.extend(newly);
        }
        let tail = PyannoteVad::stitch_windows(&windows, f_step, total_samp, true);
        emitted.extend(tail.into_iter().skip(emitted.len()));

        assert_eq!(emitted.len(), full.len(), "chunk count mismatch");
        for (i, (a, b)) in emitted.iter().zip(full.iter()).enumerate() {
            assert_eq!((a.start, a.end), (b.start, b.end), "chunk {i} mismatch");
        }
    }
}
