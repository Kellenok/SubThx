//! Japanese punctuation restoration and sentence-boundary splitting using
//! `AstroNier/japanese-punctuation-onnx` (char-level BERT int8 ONNX, ~88 MB, CPU).
//!
//! Runs on long chunks (>= 3.5 s) from non-Whisper Japanese ASR models
//! (Haas, Parakeet-JA, Kitsune) and maps predicted `。`/`？` boundaries (plus
//! fallback `、` boundaries on single sentences > 5.5 s) back to the 80 ms
//! per-token timestamps from `transcribe_tokens_with`.

use crate::asr::{Chunk, TimedWord};
use crate::batch::py_strip;
use crate::vad::{session_with, Device};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Minimum chunk duration (seconds) before running punctuation model inference.
const MIN_SPLIT_DUR_S: f64 = 3.5;
/// Minimum non-punctuation characters required to run BERT inference.
const MIN_SPLIT_CHARS: usize = 8;
/// BERT max sequence length minus `[CLS]` and `[SEP]`.
const MAX_WINDOW_CHARS: usize = 510;
/// Pad (0.15 s at 16 kHz) kept around first/last token when trimming dead air from VAD edges.
const EDGE_PAD_SAMPLES: usize = 2400;
/// Single-sentence segments still longer than this (5.5 s) get a fallback split at a comma (`、`).
const COMMA_SPLIT_THRESHOLD_SAMPLES: usize = 88_000;
/// Minimum duration (1.5 s) and non-punct chars for each half of a comma split.
const MIN_COMMA_HALF_SAMPLES: usize = 24_000;
const MIN_COMMA_HALF_CHARS: usize = 4;
/// Tiny orphan segment merge thresholds.
const MIN_SEG_CHARS: usize = 2;
const MIN_SEG_DUR_SAMPLES: usize = 7200; // 0.45 s at 16 kHz
const MAX_MERGED_DUR_SAMPLES: usize = 104_000; // 6.5 s at 16 kHz

pub struct JaPunct {
    session: ort::session::Session,
    vocab: HashMap<char, i64>,
    cls_id: i64,
    sep_id: i64,
    unk_id: i64,
    pad_id: i64,
    batch_size: usize,
}

#[derive(Clone, Copy, Debug)]
struct CharPos {
    ch: char,
    start_sample: usize,
    end_sample: usize,
}

#[derive(Clone, Debug)]
struct Seg {
    start_idx: usize,
    end_idx: usize, // inclusive index into `chars`
    text: String,
    non_punct_chars: usize,
    start_sample: usize,
    end_sample: usize,
}

fn is_sent_end(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '!' | '?')
}

fn is_comma(c: char) -> bool {
    matches!(c, '、' | ',' | '，')
}

fn is_strip_char(c: char) -> bool {
    c.is_whitespace() || matches!(c, '、' | '。' | '？' | '！' | '?' | '!' | ',' | '.' | '，' | '．')
}

fn is_closing_bracket(c: char) -> bool {
    matches!(c, '」' | '』' | '）' | ')' | '】' | '》')
}

impl JaPunct {
    /// Returns true if `<models>/ja-punct` has `vocab.txt` and either `punct.fp16.onnx` or `punct.int8.onnx`.
    pub fn exists(models_dir: &Path) -> bool {
        let dir = models_dir.join("ja-punct");
        dir.join("vocab.txt").exists() && (dir.join("punct.fp16.onnx").exists() || dir.join("punct.int8.onnx").exists())
    }

    pub fn load(models_dir: &Path, device: Device) -> Result<JaPunct, String> {
        let dir = models_dir.join("ja-punct");
        let vocab_path = dir.join("vocab.txt");
        let fp16_path = dir.join("punct.fp16.onnx");
        let int8_path = dir.join("punct.int8.onnx");

        let raw = std::fs::read_to_string(&vocab_path).map_err(|e| format!("{}: {e}", vocab_path.display()))?;
        let mut vocab = HashMap::new();
        let mut cls_id = None;
        let mut sep_id = None;
        let mut unk_id = None;
        let mut pad_id = 0i64;
        for (idx, line) in raw.lines().enumerate() {
            let id = idx as i64;
            match line {
                "[PAD]" => pad_id = id,
                "[CLS]" => cls_id = Some(id),
                "[SEP]" => sep_id = Some(id),
                "[UNK]" => unk_id = Some(id),
                s => {
                    let mut it = s.chars();
                    if let (Some(ch), None) = (it.next(), it.next()) {
                        vocab.insert(ch, id);
                    }
                }
            }
        }
        let cls_id = cls_id.ok_or_else(|| format!("{}: missing [CLS]", vocab_path.display()))?;
        let sep_id = sep_id.ok_or_else(|| format!("{}: missing [SEP]", vocab_path.display()))?;
        let unk_id = unk_id.ok_or_else(|| format!("{}: missing [UNK]", vocab_path.display()))?;

        // CUDA fp16 (batched, ~0.23 ms/cue); fallback to CPU int8 (batched, ~3.5 ms/cue).
        let use_cuda_fp16 = device == Device::Cuda && fp16_path.exists();
        let (model_path, run_dev, batch_size) = if use_cuda_fp16 {
            (fp16_path, Device::Cuda, 32)
        } else if int8_path.exists() {
            (int8_path, Device::Cpu, 16)
        } else {
            (fp16_path, Device::Cpu, 16)
        };
        let session = session_with(&model_path, run_dev, true)?;
        Ok(JaPunct {
            session,
            vocab,
            cls_id,
            sep_id,
            unk_id,
            pad_id,
            batch_size,
        })
    }

    /// Run length-bucketed batched inference for multiple character windows.
    fn predict_windows(&mut self, windows: &[&[char]]) -> Result<Vec<Vec<u8>>, String> {
        let mut results: Vec<Vec<u8>> = vec![Vec::new(); windows.len()];
        if windows.is_empty() {
            return Ok(results);
        }
        let mut order: Vec<usize> = (0..windows.len()).collect();
        order.sort_unstable_by_key(|&i| windows[i].len());

        for batch_idxs in order.chunks(self.batch_size) {
            let b = batch_idxs.len();
            let max_len = batch_idxs.iter().map(|&i| windows[i].len() + 2).max().unwrap_or(2);
            let mut input_ids = vec![self.pad_id; b * max_len];
            let mut mask = vec![0i64; b * max_len];
            for (row, &wi) in batch_idxs.iter().enumerate() {
                let w = windows[wi];
                let base = row * max_len;
                input_ids[base] = self.cls_id;
                mask[base] = 1;
                for (j, &ch) in w.iter().enumerate() {
                    input_ids[base + 1 + j] = *self.vocab.get(&ch).unwrap_or(&self.unk_id);
                    mask[base + 1 + j] = 1;
                }
                input_ids[base + 1 + w.len()] = self.sep_id;
                mask[base + 1 + w.len()] = 1;
            }

            let out = self
                .session
                .run(ort::inputs![
                    "input_ids" => ort::value::TensorRef::from_array_view(([b, max_len], &input_ids[..])).map_err(|e| e.to_string())?,
                    "attention_mask" => ort::value::TensorRef::from_array_view(([b, max_len], &mask[..])).map_err(|e| e.to_string())?
                ])
                .map_err(|e| e.to_string())?;
            let (shape, logits) = out[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let seq_stride = shape[1] as usize;
            let num_classes = shape[2] as usize;
            for (row, &wi) in batch_idxs.iter().enumerate() {
                let wlen = windows[wi].len();
                let mut labels = Vec::with_capacity(wlen);
                let row_off = row * seq_stride * num_classes;
                for pos in 1..=wlen {
                    let slice = &logits[row_off + pos * num_classes..row_off + (pos + 1) * num_classes];
                    let mut best = 0usize;
                    for (c, &v) in slice.iter().enumerate() {
                        if v > slice[best] {
                            best = c;
                        }
                    }
                    labels.push(best as u8);
                }
                results[wi] = labels;
            }
        }
        Ok(results)
    }

    /// Batched version of [`JaPunct::split_chunk`] across all chunks of an audio file.
    pub fn split_chunks(&mut self, chunks: &[Chunk], per_chunk_tokens: &[Vec<TimedWord>]) -> Result<Vec<(usize, usize, String)>, String> {
        struct Prep {
            chunk: Chunk,
            chars: Vec<CharPos>,
            clean_chars: Vec<char>,
            clean_to_orig: Vec<usize>,
            needs_bert: bool,
        }

        let mut preps: Vec<Prep> = Vec::with_capacity(chunks.len());
        for (&chunk, tokens) in chunks.iter().zip(per_chunk_tokens.iter()) {
            let chars = build_char_timeline(tokens);
            let dur_s = chunk.end.saturating_sub(chunk.start) as f64 / 16000.0;
            let mut clean_chars = Vec::new();
            let mut clean_to_orig = Vec::new();
            if dur_s >= MIN_SPLIT_DUR_S && !chars.is_empty() {
                clean_chars.reserve(chars.len());
                clean_to_orig.reserve(chars.len());
                for (i, cp) in chars.iter().enumerate() {
                    if !is_strip_char(cp.ch) {
                        clean_chars.push(cp.ch);
                        clean_to_orig.push(i);
                    }
                }
            }
            let needs_bert = dur_s >= MIN_SPLIT_DUR_S && clean_chars.len() >= MIN_SPLIT_CHARS;
            preps.push(Prep {
                chunk,
                chars,
                clean_chars,
                clean_to_orig,
                needs_bert,
            });
        }

        // Collect all BERT windows across all long chunks and run in one length-bucketed batch pass.
        let mut window_slices: Vec<&[char]> = Vec::new();
        let mut window_owners: Vec<usize> = Vec::new();
        for (idx, p) in preps.iter().enumerate() {
            if p.needs_bert {
                for w in p.clean_chars.chunks(MAX_WINDOW_CHARS) {
                    window_slices.push(w);
                    window_owners.push(idx);
                }
            }
        }
        let win_labels = self.predict_windows(&window_slices)?;
        let mut labels_by_chunk: Vec<Vec<u8>> = vec![Vec::new(); preps.len()];
        for (owner, labs) in window_owners.into_iter().zip(win_labels.into_iter()) {
            labels_by_chunk[owner].extend_from_slice(&labs);
        }

        let mut out = Vec::with_capacity(chunks.len());
        for (idx, p) in preps.iter().enumerate() {
            if p.chars.is_empty() {
                continue;
            }
            let dur_s = p.chunk.end.saturating_sub(p.chunk.start) as f64 / 16000.0;
            if dur_s < MIN_SPLIT_DUR_S {
                let full_text: String = p.chars.iter().map(|c| c.ch).collect();
                let trimmed = py_strip(&full_text);
                if !trimmed.is_empty() {
                    let (s, e) = trim_outer_edges(p.chunk, &p.chars);
                    out.push((s, e, trimmed.to_string()));
                }
            } else {
                out.extend(apply_splits(p.chunk, &p.chars, &p.clean_to_orig, &labels_by_chunk[idx]));
            }
        }
        Ok(out)
    }

    /// Predict per-character punctuation class (`0=""`, `1="、"`, `2="。"`, `3="？"`)
    /// for punctuation-free Japanese characters.
    pub fn predict_labels(&mut self, clean_chars: &[char]) -> Result<Vec<u8>, String> {
        let windows: Vec<&[char]> = clean_chars.chunks(MAX_WINDOW_CHARS).collect();
        let res = self.predict_windows(&windows)?;
        Ok(res.into_iter().flatten().collect())
    }

    /// Split a long ASR chunk into sentence-level `(start_sample, end_sample, text)`
    /// cues using 80 ms `TimedWord` timestamps and predicted `。`/`？` (plus fallback `、`)
    /// boundaries. Also trims dead-air edges when tokens occupy only part of a long VAD chunk.
    pub fn split_chunk(&mut self, chunk: Chunk, tokens: &[TimedWord]) -> Result<Vec<(usize, usize, String)>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let chars = build_char_timeline(tokens);
        if chars.is_empty() {
            return Ok(Vec::new());
        }
        let dur_s = chunk.end.saturating_sub(chunk.start) as f64 / 16000.0;
        let full_text: String = chars.iter().map(|c| c.ch).collect();
        let trimmed = py_strip(&full_text);
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        if dur_s < MIN_SPLIT_DUR_S {
            let (s, e) = trim_outer_edges(chunk, &chars);
            return Ok(vec![(s, e, trimmed.to_string())]);
        }

        let mut clean_chars = Vec::with_capacity(chars.len());
        let mut clean_to_orig = Vec::with_capacity(chars.len());
        for (i, cp) in chars.iter().enumerate() {
            if !is_strip_char(cp.ch) {
                clean_chars.push(cp.ch);
                clean_to_orig.push(i);
            }
        }

        // Only run BERT inference if there are enough characters; still run `apply_splits`
        // so existing ASR sentence marks (e.g. `動ける?こっち!`) and dead-air edges are handled.
        let labels = if clean_chars.len() >= MIN_SPLIT_CHARS {
            self.predict_labels(&clean_chars)?
        } else {
            Vec::new()
        };
        Ok(apply_splits(chunk, &chars, &clean_to_orig, &labels))
    }
}

fn trim_outer_edges(chunk: Chunk, chars: &[CharPos]) -> (usize, usize) {
    let first_tok = chars.first().map(|c| c.start_sample).unwrap_or(chunk.start);
    let last_tok = chars.last().map(|c| c.end_sample).unwrap_or(chunk.end);
    let s = first_tok.saturating_sub(EDGE_PAD_SAMPLES).max(chunk.start).min(chunk.end);
    let e = (last_tok + EDGE_PAD_SAMPLES).min(chunk.end).max(s);
    (s, e)
}

fn build_char_timeline(tokens: &[TimedWord]) -> Vec<CharPos> {
    let mut chars = Vec::new();
    for tok in tokens {
        let tok_chars: Vec<char> = tok.text.chars().collect();
        let m = tok_chars.len();
        if m == 0 {
            continue;
        }
        let span = tok.end_sample.saturating_sub(tok.start_sample);
        for (j, ch) in tok_chars.into_iter().enumerate() {
            let s = tok.start_sample + span * j / m;
            let e = tok.start_sample + span * (j + 1) / m;
            chars.push(CharPos {
                ch,
                start_sample: s,
                end_sample: e.max(s),
            });
        }
    }
    chars
}

fn build_seg(chunk: Chunk, chars: &[CharPos], mut start_idx: usize, end_idx: usize, trailing_mark: Option<char>) -> Option<Seg> {
    if start_idx > end_idx || end_idx >= chars.len() {
        return None;
    }
    while start_idx <= end_idx && (is_comma(chars[start_idx].ch) || chars[start_idx].ch.is_whitespace()) {
        start_idx += 1;
    }
    if start_idx > end_idx {
        return None;
    }
    let mut raw = String::with_capacity(end_idx - start_idx + 2);
    let mut non_punct = 0usize;
    for cp in &chars[start_idx..=end_idx] {
        raw.push(cp.ch);
        if !is_strip_char(cp.ch) {
            non_punct += 1;
        }
    }
    if let Some(m) = trailing_mark {
        raw.push(m);
    }
    let t = py_strip(&raw);
    if t.is_empty() || non_punct == 0 {
        return None;
    }
    let s = chars[start_idx].start_sample.clamp(chunk.start, chunk.end);
    let e = chars[end_idx].end_sample.clamp(s, chunk.end);
    Some(Seg {
        start_idx,
        end_idx,
        text: t.to_string(),
        non_punct_chars: non_punct,
        start_sample: s,
        end_sample: e,
    })
}

/// Apply existing ASR sentence-ending marks (`。！？!?`), predicted AstroNier
/// `。`/`？` labels, and fallback `、` comma splits on segments still > 5.5 s.
fn apply_splits(chunk: Chunk, chars: &[CharPos], clean_to_orig: &[usize], labels: &[u8]) -> Vec<(usize, usize, String)> {
    let n = chars.len();
    if n == 0 {
        return Vec::new();
    }

    let mut breaks: HashMap<usize, Option<char>> = HashMap::new();
    let mut commas: HashSet<usize> = HashSet::new();

    // 1. Existing sentence-ending marks and commas emitted by ASR.
    for (i, cp) in chars.iter().enumerate() {
        if is_sent_end(cp.ch) {
            let mut end_i = i;
            while end_i + 1 < n && is_closing_bracket(chars[end_i + 1].ch) {
                end_i += 1;
            }
            breaks.insert(end_i, None);
        } else if is_comma(cp.ch) {
            commas.insert(i);
        }
    }

    // 2. Model-predicted sentence breaks (`2 = 。`, `3 = ？`) and commas (`1 = 、`).
    for (&orig_i, &lab) in clean_to_orig.iter().zip(labels.iter()) {
        if lab == 1 {
            if orig_i + 1 < n && !is_sent_end(chars[orig_i + 1].ch) && !is_comma(chars[orig_i + 1].ch) {
                commas.insert(orig_i);
            }
            continue;
        }
        if lab != 2 && lab != 3 {
            continue;
        }
        if orig_i + 1 < n && is_sent_end(chars[orig_i + 1].ch) {
            continue;
        }
        let mut split_i = orig_i;
        while split_i + 1 < n && is_closing_bracket(chars[split_i + 1].ch) {
            split_i += 1;
        }
        let mark = if lab == 3 { '？' } else { '。' };
        breaks.entry(split_i).or_insert(Some(mark));
    }

    // Build sentence-level segments.
    let mut segs: Vec<Seg> = Vec::new();
    let mut seg_start_idx = 0usize;
    for i in 0..n {
        if let Some(&insert_mark) = breaks.get(&i) {
            let is_internal = i + 1 < n;
            let trailing = insert_mark.filter(|&m| is_internal || m == '？');
            if let Some(seg) = build_seg(chunk, chars, seg_start_idx, i, trailing) {
                segs.push(seg);
            }
            seg_start_idx = i + 1;
        }
    }
    if seg_start_idx < n {
        if let Some(seg) = build_seg(chunk, chars, seg_start_idx, n - 1, None) {
            segs.push(seg);
        }
    }
    if segs.is_empty() {
        return Vec::new();
    }

    // Trim dead air on outer boundaries while keeping a 0.15s pad inside the VAD chunk.
    let (outer_s, outer_e) = trim_outer_edges(chunk, chars);
    segs.first_mut().unwrap().start_sample = outer_s;
    segs.last_mut().unwrap().end_sample = outer_e;

    // Fallback: split any single-sentence segment still > 5.5 s at the comma closest to its midpoint.
    let mut i = 0;
    while i < segs.len() {
        let dur = segs[i].end_sample.saturating_sub(segs[i].start_sample);
        if dur > COMMA_SPLIT_THRESHOLD_SAMPLES {
            let s_idx = segs[i].start_idx;
            let e_idx = segs[i].end_idx;
            let seg_s = segs[i].start_sample;
            let seg_e = segs[i].end_sample;
            let mid = (seg_s + seg_e) / 2;

            // Prefix non-punct count to ensure both halves have >= MIN_COMMA_HALF_CHARS.
            let mut best_cut: Option<(usize, usize)> = None; // (char_idx, dist_to_mid)
            let mut left_non_punct = 0usize;
            let total_non_punct = segs[i].non_punct_chars;
            for c_idx in s_idx..e_idx {
                if !is_strip_char(chars[c_idx].ch) {
                    left_non_punct += 1;
                }
                if !commas.contains(&c_idx) {
                    continue;
                }
                let right_non_punct = total_non_punct.saturating_sub(left_non_punct);
                if left_non_punct < MIN_COMMA_HALF_CHARS || right_non_punct < MIN_COMMA_HALF_CHARS {
                    continue;
                }
                let cut_sample = chars[c_idx].end_sample.clamp(seg_s, seg_e);
                let left_dur = cut_sample.saturating_sub(seg_s);
                let right_dur = seg_e.saturating_sub(cut_sample);
                if left_dur < MIN_COMMA_HALF_SAMPLES || right_dur < MIN_COMMA_HALF_SAMPLES {
                    continue;
                }
                let dist = cut_sample.abs_diff(mid);
                if best_cut.map_or(true, |(_, best_d)| dist < best_d) {
                    best_cut = Some((c_idx, dist));
                }
            }

            if let Some((cut_idx, _)) = best_cut {
                // Preserve any trailing mark that was on the original segment (e.g. predicted `。`/`？`).
                let orig_trailing = segs[i]
                    .text
                    .chars()
                    .last()
                    .filter(|&c| is_sent_end(c) && chars[e_idx].ch != c);
                if let (Some(mut left), Some(mut right)) = (
                    build_seg(chunk, chars, s_idx, cut_idx, None),
                    build_seg(chunk, chars, cut_idx + 1, e_idx, orig_trailing),
                ) {
                    left.start_sample = seg_s;
                    right.end_sample = seg_e;
                    if right.start_sample < left.end_sample {
                        right.start_sample = left.end_sample;
                    }
                    segs[i] = left;
                    segs.insert(i + 1, right);
                    continue; // re-check left half in case original was > 11 s
                }
            }
        }
        i += 1;
    }

    // Enforce monotonic non-overlapping boundaries.
    for i in 1..segs.len() {
        let prev_end = segs[i - 1].end_sample;
        if segs[i].start_sample < prev_end {
            segs[i].start_sample = prev_end;
        }
        if segs[i].end_sample < segs[i].start_sample {
            segs[i].end_sample = segs[i].start_sample;
        }
    }

    // Merge tiny orphan stubs (<= 2 non-punct chars AND < 0.45 s) into the shorter neighbor.
    let mut i = 0;
    while i < segs.len() && segs.len() > 1 {
        let dur = segs[i].end_sample.saturating_sub(segs[i].start_sample);
        if segs[i].non_punct_chars <= MIN_SEG_CHARS && dur < MIN_SEG_DUR_SAMPLES {
            let left_dur = if i > 0 {
                Some(segs[i - 1].end_sample.saturating_sub(segs[i - 1].start_sample))
            } else {
                None
            };
            let right_dur = if i + 1 < segs.len() {
                Some(segs[i + 1].end_sample.saturating_sub(segs[i + 1].start_sample))
            } else {
                None
            };
            let merge_left = match (left_dur, right_dur) {
                (Some(l), Some(r)) => l <= r,
                (Some(_), None) => true,
                _ => false,
            };
            if merge_left {
                let combined_dur = segs[i].end_sample.saturating_sub(segs[i - 1].start_sample);
                if combined_dur <= MAX_MERGED_DUR_SAMPLES {
                    let cur = segs.remove(i);
                    segs[i - 1].text.push_str(&cur.text);
                    segs[i - 1].non_punct_chars += cur.non_punct_chars;
                    segs[i - 1].end_idx = cur.end_idx;
                    segs[i - 1].end_sample = cur.end_sample;
                    continue;
                }
            } else if i + 1 < segs.len() {
                let combined_dur = segs[i + 1].end_sample.saturating_sub(segs[i].start_sample);
                if combined_dur <= MAX_MERGED_DUR_SAMPLES {
                    let cur = segs.remove(i);
                    segs[i].text = format!("{}{}", cur.text, segs[i].text);
                    segs[i].non_punct_chars += cur.non_punct_chars;
                    segs[i].start_idx = cur.start_idx;
                    segs[i].start_sample = cur.start_sample;
                    continue;
                }
            }
        }
        i += 1;
    }

    segs.into_iter().map(|s| (s.start_sample, s.end_sample, s.text)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_and_preserves_timestamps() {
        let chunk = Chunk { start: 16_000, end: 112_000 }; // 1.0s .. 7.0s
        let tokens = vec![
            TimedWord { text: "もう".into(), start_sample: 17_600, end_sample: 24_000 },
            TimedWord { text: "見えますか".into(), start_sample: 24_000, end_sample: 40_000 },
            TimedWord { text: "やっぱり".into(), start_sample: 41_600, end_sample: 56_000 },
            TimedWord { text: "スピってます".into(), start_sample: 56_000, end_sample: 80_000 },
            TimedWord { text: "現実主義".into(), start_sample: 81_600, end_sample: 110_000 },
        ];
        let chars = build_char_timeline(&tokens);
        let clean_to_orig: Vec<usize> = (0..chars.len()).collect();
        let mut labels = vec![0u8; chars.len()];
        labels[6] = 3;
        labels[16] = 2;

        let out = apply_splits(chunk, &chars, &clean_to_orig, &labels);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], (16_000, 40_000, "もう見えますか？".to_string()));
        assert_eq!(out[1], (41_600, 80_000, "やっぱりスピってます。".to_string()));
        assert_eq!(out[2], (81_600, 112_000, "現実主義".to_string()));
    }

    #[test]
    fn preserves_existing_exclamation_without_doubling() {
        let chunk = Chunk { start: 0, end: 80_000 };
        let tokens = vec![
            TimedWord { text: "すごい！".into(), start_sample: 0, end_sample: 32_000 },
            TimedWord { text: "本当ですね".into(), start_sample: 33_600, end_sample: 80_000 },
        ];
        let chars = build_char_timeline(&tokens);
        let mut clean_to_orig = Vec::new();
        for (i, cp) in chars.iter().enumerate() {
            if !is_strip_char(cp.ch) {
                clean_to_orig.push(i);
            }
        }
        let mut labels = vec![0u8; clean_to_orig.len()];
        labels[2] = 2;

        let out = apply_splits(chunk, &chars, &clean_to_orig, &labels);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].2, "すごい！");
        assert_eq!(out[1].2, "本当ですね");
    }

    #[test]
    fn fallback_comma_split_and_edge_trimming() {
        // 8.0s chunk where actual speech is 0.0..7.0s (single sentence with a comma at 3.5s)
        let chunk = Chunk { start: 0, end: 128_000 };
        let tokens = vec![
            TimedWord { text: "手伝えることもあるかもしれないし".into(), start_sample: 16_000, end_sample: 64_000 },
            TimedWord { text: "勝手に動かれても困るんで。".into(), start_sample: 65_600, end_sample: 112_000 },
        ];
        let chars = build_char_timeline(&tokens);
        let mut clean_to_orig = Vec::new();
        for (i, cp) in chars.iter().enumerate() {
            if !is_strip_char(cp.ch) {
                clean_to_orig.push(i);
            }
        }
        let mut labels = vec![0u8; clean_to_orig.len()];
        labels[15] = 1; // comma after 'し'

        let out = apply_splits(chunk, &chars, &clean_to_orig, &labels);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, 16_000 - EDGE_PAD_SAMPLES);
        assert_eq!(out[0].2, "手伝えることもあるかもしれないし");
        assert_eq!(out[1].1, 112_000 + EDGE_PAD_SAMPLES);
        assert_eq!(out[1].2, "勝手に動かれても困るんで。");
    }

    #[test]
    fn splits_short_existing_punct_even_without_model_labels() {
        let chunk = Chunk { start: 0, end: 104_000 };
        let tokens = vec![
            TimedWord { text: "動ける?".into(), start_sample: 16_000, end_sample: 32_000 },
            TimedWord { text: "こっち!".into(), start_sample: 80_000, end_sample: 96_000 },
        ];
        let chars = build_char_timeline(&tokens);
        let out = apply_splits(chunk, &chars, &[], &[]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], (16_000 - EDGE_PAD_SAMPLES, 32_000, "動ける?".to_string()));
        assert_eq!(out[1], (80_000, 96_000 + EDGE_PAD_SAMPLES, "こっち!".to_string()));
    }
}
