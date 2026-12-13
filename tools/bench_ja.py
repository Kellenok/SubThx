"""Benchmark all Japanese ASR models in subthx across 5 real-world domains (~4.5 h):
  1. Anki Studio      : Cards N1-N5 narrator sentences (297 clips, ~29m)
  2. Anki Mining      : Cards Mining subs2srs non-TTS (349 clips, ~30m)
  3. Anime (2 titles) : Oroka na Tenshi EP01 (24m) + Maboroshi 2024 (first 40m, Netflix CC)
  4. Drama (2 titles) : Kujaku no Dance EP02 (45m) + Anata no Ban Desu E05 (45m, TV CC)
  5. Audiobooks (2)   : クラスの大嫌いな女子 6 (45m) + 義妹生活 1 (30m)

Subtitle cleaning for fair CER:
  - Strips HTML/ASS tags, speaker/SFX/furigana parens, CC markers (＜＞《》➡→←), music (♪♫)
  - Deduplicates rolling TV CC lines (4-line window)
  - Normalizes ～/〜/~ -> ー, NFKC, keeps letters/numbers/kana/kanji/ー
  - Masks hypothesis cues to active reference subtitle intervals (+/- 2s) on synced episodes
    so OP/ED songs and instrumental credits are not counted as false insertions.

Usage:
  python tools/bench_ja.py [--device cuda] [--models ...] [--force]
"""

import argparse
import json
import random
import re
import shutil
import sqlite3
import subprocess
import tempfile
import unicodedata
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUBTHX = ROOT / "target" / "release" / "subthx.exe"
WORK = ROOT / "target" / "bench_ja_cache"

ANKI_DB = Path(r"C:\Users\user\AppData\Roaming\Anki2\User 1\collection.anki2")
ANKI_MEDIA = Path(r"C:\Users\user\AppData\Roaming\Anki2\User 1\collection.media")

ANIME1_VID = Path(r"E:\Anime\Oroka na Tenshi wa Akuma to Odoru\[SubsPlease] Oroka na Tenshi wa Akuma to Odoru - 01 (1080p) [77CC15BA].mkv")
ANIME1_SRT = Path(r"E:\Anime\Oroka na Tenshi wa Akuma to Odoru\[SubsPlease] Oroka na Tenshi wa Akuma to Odoru - 01 (1080p) [77CC15BA].ja.srt")

ANIME2_VID = Path(r"E:\Anime\Maboroshi 2024\Maboroshi.2024.1080p.NF.WEB-DL.DDP5.1.H.264-VARYG.mkv")
ANIME2_SRT = Path(r"E:\Anime\Maboroshi 2024\Maboroshi.2024.1080p.NF.WEB-DL.DDP5.1.H.264-VARYG_track8_[jpn].srt")
ANIME2_SECONDS = 40 * 60

ANIME3_VID = Path(r"E:\Anime\Sousou no Frieren\[SubsPlease] Sousou no Frieren - 23 (1080p) [1310F3C5].mkv")
ANIME3_SRT = Path(r"E:\Anime\Sousou no Frieren\[SubsPlease] Sousou no Frieren - 23 (1080p) [1310F3C5].ja.srt")

ANIME4_VID = Path(r"E:\Anime\Majo to Yajuu\[Erai-raws] Majo to Yajuu - 07 [1080p][HEVC][Multiple Subtitle][1681AA21].mkv")
ANIME4_SRT = Path(r"E:\Anime\Majo to Yajuu\[Erai-raws] Majo to Yajuu - 07 [1080p][HEVC][Multiple Subtitle][1681AA21].srt")

DRAMA1_VID = Path(r"E:\[MagicStar] Kujaku no Dance, Dare ga Mita？ EP02 [WEBDL] [1080p] [JPN_SUB]\[MagicStar] Kujaku no Dance, Dare ga Mita？ EP02 [WEBDL] [1080p].mkv")
DRAMA1_SRT = Path(r"E:\[MagicStar] Kujaku no Dance, Dare ga Mita？ EP02 [WEBDL] [1080p] [JPN_SUB]\[MagicStar] Kujaku no Dance, Dare ga Mita？ EP02 [WEBDL] [1080p].srt")

DRAMA2_VID = Path(r"E:\Anata no Ban Desu\[NSBC] Anata no Ban Desu E05 [WEBDL] [1080p].mkv")
DRAMA2_SRT = Path(r"E:\Anata no Ban Desu\あなたの番です\あなたの番です＃05_retimed.srt")

BOOK1_M4B = Path(r"E:\audiobooks\盤上の向日葵（上） [B0HDYV5RJQ].m4b")
BOOK1_SRT = Path(r"E:\audiobooks\盤上の向日葵（上） [B0HDYV5RJQ].srt")
BOOK1_START = 0
BOOK1_SECONDS = 35 * 60

BOOK2_M4B = Path(r"E:\audiobooks\[4巻] 死亡遊戯で飯を食う。4_ (KADOKAWA) [B0GV2RV6YT].m4b")
BOOK2_SRT = Path(r"E:\audiobooks\[4巻] 死亡遊戯で飯を食う。4_ (KADOKAWA) [B0GV2RV6YT].ja.srt")
BOOK2_START = 160  # starts at matched chapter "0．クラウディビーチ──第八日" (155.4s)
BOOK2_SECONDS = 35 * 60

BOOK3_M4B = Path(r"E:\audiobooks\さようなら、私たちに優しくなかった、すべての人々　ガガガ文庫_ (小学館) [B0HN5R459R].m4b")
BOOK3_SRT = Path(r"E:\audiobooks\さようなら、私たちに優しくなかった、すべての人々　ガガガ文庫_ (小学館) [B0HN5R459R].ja.srt")
BOOK3_START = 0
BOOK3_SECONDS = 35 * 60

YT_GT_DIR = WORK / "youtube_gt"
YT1_VID = Path(r"G:\JP\asb-whisper\SyncCache\c5cEmBG5bb0.webm")
YT1_SRT = YT_GT_DIR / "yt_tedx_17m.gt.srt"
YT1_AUTO = YT_GT_DIR / "yt_tedx_17m.yt_auto.srt"
YT2_VID = Path(r"G:\JP\asb-whisper\SyncCache\VQLwZkh4OO8.webm")
YT2_TXT = YT_GT_DIR / "yt_vlog_19m.gt.txt"
YT2_AUTO = YT_GT_DIR / "yt_vlog_19m.yt_auto.srt"
YT3_VID = Path(r"G:\JP\asb-whisper\SyncCache\bA20RgnMyuk.webm")
YT3_TXT = YT_GT_DIR / "yt_hololive_10m.gt.txt"
YT3_AUTO = YT_GT_DIR / "yt_hololive_10m.yt_auto.srt"
YT4_VID = Path(r"G:\JP\asb-whisper\SyncCache\yr9cYwx6VmQ.webm")
YT4_TXT = YT_GT_DIR / "yt_talkshow_15m.gt.txt"
YT4_AUTO = YT_GT_DIR / "yt_talkshow_15m.yt_auto.srt"
YT4_SECONDS = 15 * 60

DEFAULT_MODELS = [
    "kitsune-p0.05b",
    "kitsune-p0.1b",
    "kitsune-p0.3b",
    "parakeet-ja",
    "haas-ja-v1.0",
    "cohere-2.0-nano",
    "cohere-2.0",
    "whisper-ja-anime-v0.3",
    "whisper-ja-760m",
    "whisper-large-v3-turbo",
]


def myers_levenshtein(a: str, b: str) -> int:
    """Exact Levenshtein edit distance via Myers (1999) bit-parallel algorithm."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    m = len(b)
    peq: dict[str, int] = {}
    for i, ch in enumerate(b):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    pv = (1 << m) - 1
    mv = 0
    score = m
    high_bit = 1 << (m - 1)
    mask = (1 << m) - 1
    for ch in a:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return score


def clean_line_cc(line: str) -> str:
    """Strip HTML/ASS tags, speaker/SFX/furigana parens, CC markers, and music lines."""
    if "♪" in line or "♫" in line:
        return ""
    s = re.sub(r"<[^>]+>", "", line)
    s = re.sub(r"\{[^}]+\}", "", s)
    for _ in range(2):
        s = re.sub(r"[（(][^）()]*[）)]", "", s)
    s = re.sub(r"\[[^\]]*\]", "", s)
    s = re.sub(r"[＜＞《》➡→←]", "", s)
    return s.strip()


def norm_ja(text: str) -> str:
    """Normalize Japanese text for CER: NFKC, ～/〜/~ -> ー, keep letters/numbers/kana/kanji/ー."""
    s = unicodedata.normalize("NFKC", text)
    s = s.replace("~", "ー").replace("～", "ー").replace("〜", "ー")
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N") or ch == "ー":
            out.append(ch.lower())
    return "".join(out)


def parse_srt_clean(
    path: Path,
    max_end: float | None = None,
    min_start: float = 0.0,
    skip_star: bool = False,
) -> list[tuple[float, float, str]]:
    """Parse SRT with CC cleaning and 4-line rolling duplicate removal."""
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    ts_re = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
    cues = []
    recent_lines: list[str] = []
    for block in re.split(r"\r?\n\r?\n", raw):
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if len(lines) < 2:
            continue
        m = None
        idx = 0
        for i, l in enumerate(lines[:2]):
            m = ts_re.search(l)
            if m:
                idx = i + 1
                break
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
        t0 = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        t1 = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        if t0 < min_start:
            continue
        if max_end is not None and t1 > max_end:
            continue
        # Strip multiline parenthetical speaker/SFX blocks before per-line dedup
        body = "\n".join(lines[idx:])
        if skip_star and body.lstrip().startswith("＊"):
            continue
        for _ in range(2):
            body = re.sub(r"[（(][^）()]*[）)]", "", body)
        kept = []
        for raw_line in body.splitlines():
            cl = clean_line_cc(raw_line)
            nk = norm_ja(cl)
            if not nk:
                continue
            if any(nk == r for r in recent_lines):
                continue
            kept.append(cl)
            recent_lines.append(nk)
            if len(recent_lines) > 4:
                recent_lines.pop(0)
        if kept:
            cues.append((t0 - min_start, t1 - min_start, " ".join(kept)))
    return cues


def decode_to_pcm16(path: Path) -> bytes:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    return subprocess.check_output(cmd)


def build_anki_bucket(name: str, deck_name: str, require_tag: str | None, exclude_tts: bool, limit: int) -> tuple[Path, Path]:
    wav_path = WORK / f"{name}.wav"
    meta_path = WORK / f"{name}.json"
    if wav_path.exists() and meta_path.exists():
        return wav_path, meta_path

    print(f"Preparing Anki bucket '{name}'...")
    with tempfile.TemporaryDirectory() as td:
        tmp_db = Path(td) / "col.anki2"
        shutil.copy2(ANKI_DB, tmp_db)
        for ext in ("-wal", "-shm"):
            p = Path(str(ANKI_DB) + ext)
            if p.exists():
                shutil.copy2(p, str(tmp_db) + ext)
        con = sqlite3.connect(tmp_db)
        try:
            decks = {did: dn.replace("\x1f", " ") for did, dn in con.execute("SELECT id, name FROM decks").fetchall()}
            target_did = next((did for did, dn in decks.items() if dn == deck_name or deck_name in dn), None)
            if target_did is None:
                raise RuntimeError(f"Deck {deck_name!r} not found (have: {list(decks.values())})")
            notetypes = {}
            for nid, _ in con.execute("SELECT id, name FROM notetypes").fetchall():
                flds = [r[0] for r in con.execute("SELECT name FROM fields WHERE ntid=? ORDER BY ord", (nid,)).fetchall()]
                notetypes[nid] = flds
            rows = con.execute("""
                SELECT DISTINCT n.id, n.mid, n.tags, n.flds
                FROM notes n JOIN cards c ON c.nid = n.id
                WHERE c.did = ?
                ORDER BY n.id
            """, (target_did,)).fetchall()
        finally:
            con.close()

    candidates = []
    for nid, mid, tags, flds_str in rows:
        tag_set = set(tags.split())
        if require_tag and require_tag not in tag_set:
            continue
        fmap = dict(zip(notetypes[mid], flds_str.split("\x1f")))
        sa = fmap.get("SentenceAudio", "")
        sent = fmap.get("Sentence", "")
        m_snd = re.search(r"\[sound:([^\]]+)\]", sa)
        if not m_snd:
            continue
        fn = m_snd.group(1)
        if exclude_tts and any(k in fn.upper() for k in ("VOICEVOX", "TTS", "EDGETTS")):
            continue
        audio_file = ANKI_MEDIA / fn
        if not audio_file.exists():
            continue
        clean = clean_line_cc(sent)
        if len(norm_ja(clean)) < 3:
            continue
        candidates.append((audio_file, clean))

    rng = random.Random(42)
    rng.shuffle(candidates)
    selected = candidates[:limit]

    silence = b"\x00\x00" * (16000 * 2)
    meta = []
    pos_samples = 0
    WORK.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        lead = b"\x00\x00" * 8000
        wf.writeframes(lead)
        pos_samples += 8000
        for audio_file, text in selected:
            try:
                pcm = decode_to_pcm16(audio_file)
            except Exception:
                continue
            n_samp = len(pcm) // 2
            if n_samp < 4000 or n_samp > 16000 * 25:
                continue
            start_s = pos_samples / 16000.0
            end_s = (pos_samples + n_samp) / 16000.0
            wf.writeframes(pcm)
            wf.writeframes(silence)
            pos_samples += n_samp + 16000 * 2
            meta.append({"start": start_s, "end": end_s, "text": text})

    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  {name}: {len(meta)} clips, {pos_samples / 16000 / 60:.1f} min total")
    return wav_path, meta_path


def build_trimmed_clip(name: str, src_media: Path, seconds: int, start_s: int = 0) -> Path:
    wav_path = WORK / f"{name}.wav"
    if wav_path.exists():
        return wav_path
    print(f"Extracting {seconds // 60}m clip '{name}' (start={start_s}s)...")
    WORK.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src_media)]
    if start_s > 0:
        cmd += ["-ss", str(start_s)]
    cmd += ["-t", str(seconds), "-ac", "1", "-ar", "16000", str(wav_path)]
    subprocess.check_call(cmd)
    return wav_path


def run_subthx(audio: Path, model: str, device: str, out_srt: Path, force: bool = False) -> tuple[float, float]:
    """Run subthx gen (or reuse cached transcript + timing) and return (audio_seconds, asr_seconds)."""
    tr_json = out_srt.with_suffix(".transcripts.json")
    timing_json = out_srt.with_suffix(".timing.json")
    if not force and tr_json.exists() and timing_json.exists():
        tm = json.loads(timing_json.read_text(encoding="utf-8"))
        return tm["audio_s"], tm["asr_s"]

    cmd = [
        str(SUBTHX), "gen", str(audio),
        "-o", str(out_srt),
        "--asr", model,
        "--language", "ja",
        "--device", device,
        "--overwrite",
        "--transcripts",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"subthx failed ({model}):\n{res.stderr}")
    m = re.search(r"([\d.]+)\s+h audio:.*ASR\s+([\d.]+)s", res.stderr)
    audio_s, asr_s = (float(m.group(1)) * 3600.0, float(m.group(2))) if m else (0.0, 0.0)
    timing_json.write_text(json.dumps({"audio_s": audio_s, "asr_s": asr_s}), encoding="utf-8")
    return audio_s, asr_s


_KKS = None


def to_kana(text: str) -> str:
    """Convert Japanese text (kanji/katakana/hiragana) to normalized hiragana for Kana CER."""
    global _KKS
    if _KKS is None:
        import pykakasi
        _KKS = pykakasi.kakasi()
    s = unicodedata.normalize("NFKC", text)
    hira = "".join(item["hira"] for item in _KKS.convert(s))
    return norm_ja(hira)


def eval_clipped(meta_path: Path, tr_path: Path) -> tuple[int, int, int, int]:
    """Per-clip (edits, ref_chars, kana_edits, kana_ref_chars) for concatenated Anki WAVs."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chapters = json.loads(tr_path.read_text(encoding="utf-8"))
    hyp_cues = [c for ch in chapters if ch for c in ch]

    total_edits = 0
    total_chars = 0
    kana_edits = 0
    kana_chars = 0
    hi = 0
    n_hyp = len(hyp_cues)
    for item in meta:
        s0, s1 = item["start"] - 0.8, item["end"] + 0.8
        while hi < n_hyp and hyp_cues[hi]["end"] < s0:
            hi += 1
        parts = []
        j = hi
        while j < n_hyp and hyp_cues[j]["start"] <= s1:
            mid = 0.5 * (hyp_cues[j]["start"] + hyp_cues[j]["end"])
            if s0 <= mid <= s1:
                parts.append(hyp_cues[j]["text"])
            j += 1
        raw_ref = item["text"]
        raw_hyp = "".join(parts)
        ref = norm_ja(raw_ref)
        hyp = norm_ja(raw_hyp)
        total_edits += myers_levenshtein(ref, hyp)
        total_chars += len(ref)
        kref = to_kana(raw_ref)
        khyp = to_kana(raw_hyp)
        kana_edits += myers_levenshtein(kref, khyp)
        kana_chars += len(kref)
    return total_edits, total_chars, kana_edits, kana_chars


def eval_masked(ref_cues: list[tuple[float, float, str]], tr_path: Path, pad: float = 2.0) -> tuple[int, int, int, int]:
    """(edits, ref_chars, kana_edits, kana_ref_chars) masking hyp cues to active ref subtitle intervals (+/- pad)."""
    chapters = json.loads(tr_path.read_text(encoding="utf-8"))
    hyp_cues = [c for ch in chapters if ch for c in ch]
    intervals = []
    for t0, t1, _ in ref_cues:
        a, b = t0 - pad, t1 + pad
        if intervals and a <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], b)
        else:
            intervals.append([a, b])
    kept_hyp = []
    for c in hyp_cues:
        mid = 0.5 * (c["start"] + c["end"])
        if any(a <= mid <= b for a, b in intervals):
            kept_hyp.append(c["text"])
    raw_ref = "".join(t for _, _, t in ref_cues)
    raw_hyp = "".join(kept_hyp)
    ref = norm_ja(raw_ref)
    hyp = norm_ja(raw_hyp)
    kref = to_kana(raw_ref)
    khyp = to_kana(raw_hyp)
    return myers_levenshtein(ref, hyp), len(ref), myers_levenshtein(kref, khyp), len(kref)


def eval_fulltext(raw_ref: str, tr_path: Path) -> tuple[int, int, int, int]:
    """(edits, ref_chars, kana_edits, kana_ref_chars) against a full verbatim GT text file."""
    chapters = json.loads(tr_path.read_text(encoding="utf-8"))
    hyp_cues = [c for ch in chapters if ch for c in ch]
    raw_hyp = "".join(c["text"] for c in hyp_cues)
    ref = norm_ja(raw_ref)
    hyp = norm_ja(raw_hyp)
    kref = to_kana(raw_ref)
    khyp = to_kana(raw_hyp)
    return myers_levenshtein(ref, hyp), len(ref), myers_levenshtein(kref, khyp), len(kref)


def eval_srt_vs_fulltext(raw_ref: str, hyp_srt: Path, max_s: float | None = None) -> tuple[int, int, int, int]:
    """Evaluate an external SRT (e.g. YouTube auto-captions) against a full verbatim GT text."""
    raw_hyp = "".join(t for _, _, t in parse_srt_clean(hyp_srt, max_s))
    ref = norm_ja(raw_ref)
    hyp = norm_ja(raw_hyp)
    kref = to_kana(raw_ref)
    khyp = to_kana(raw_hyp)
    return myers_levenshtein(ref, hyp), len(ref), myers_levenshtein(kref, khyp), len(kref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--force", action="store_true", help="Re-run ASR even if cached transcripts exist")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    tango_wav, tango_meta = build_anki_bucket("anki_tango", "Cards N1-N5", None, True, 300)
    mining_wav, mining_meta = build_anki_bucket("anki_mining", "Cards Mining", "subs2srs", True, 350)
    anime2_wav = build_trimmed_clip("maboroshi_40m", ANIME2_VID, ANIME2_SECONDS)
    book1_wav = build_trimmed_clip("himawari_35m", BOOK1_M4B, BOOK1_SECONDS, BOOK1_START)
    book2_wav = build_trimmed_clip("shibou_35m", BOOK2_M4B, BOOK2_SECONDS, BOOK2_START)
    book3_wav = build_trimmed_clip("sayonara_35m", BOOK3_M4B, BOOK3_SECONDS, BOOK3_START)
    yt4_wav = build_trimmed_clip("yt_talkshow_15m", YT4_VID, YT4_SECONDS)

    # (domain, slug, audio, kind, ref)
    items = [
        ("Studio", "anki_tango_studio", tango_wav, "clipped", tango_meta),
        ("Anime", "anki_mining_anime", mining_wav, "clipped", mining_meta),
        ("Anime", "anime_ep01_24m", ANIME1_VID, "masked", parse_srt_clean(ANIME1_SRT)),
        ("Anime", "frieren_ep23_24m", ANIME3_VID, "masked", parse_srt_clean(ANIME3_SRT)),
        ("Anime", "majo_ep07_24m", ANIME4_VID, "masked", parse_srt_clean(ANIME4_SRT)),
        ("Anime", "maboroshi_40m", anime2_wav, "masked", parse_srt_clean(ANIME2_SRT, ANIME2_SECONDS)),
        ("Drama", "drama_ep02_45m", DRAMA1_VID, "masked", parse_srt_clean(DRAMA1_SRT)),
        ("Drama", "anata_e05_45m", DRAMA2_VID, "masked", parse_srt_clean(DRAMA2_SRT)),
        ("Audiobook", "himawari_35m", book1_wav, "masked", parse_srt_clean(BOOK1_SRT, BOOK1_START + BOOK1_SECONDS, BOOK1_START, skip_star=True)),
        ("Audiobook", "shibou_35m", book2_wav, "masked", parse_srt_clean(BOOK2_SRT, BOOK2_START + BOOK2_SECONDS, BOOK2_START, skip_star=True)),
        ("Audiobook", "sayonara_35m", book3_wav, "masked", parse_srt_clean(BOOK3_SRT, BOOK3_START + BOOK3_SECONDS, BOOK3_START, skip_star=True)),
        ("YouTube", "yt_tedx_17m", YT1_VID, "masked", [c for c in parse_srt_clean(YT1_SRT) if "字幕" not in c[2] and "校正" not in c[2] and "翻訳" not in c[2]]),
        ("YouTube", "yt_vlog_19m", YT2_VID, "fulltext", YT2_TXT.read_text(encoding="utf-8")),
        ("YouTube", "yt_hololive_10m", YT3_VID, "fulltext", YT3_TXT.read_text(encoding="utf-8")),
        ("YouTube", "yt_talkshow_15m", yt4_wav, "fulltext", YT4_TXT.read_text(encoding="utf-8")),
    ]

    domains = ["Studio", "Anime", "Drama", "Audiobook", "YouTube"]
    out_dir = WORK / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    dom_stats = {m: {d: [0, 0] for d in domains} for m in models}
    dom_kana_stats = {m: {d: [0, 0] for d in domains} for m in models}
    item_cers = {m: {} for m in models}
    speeds = {m: [0.0, 0.0] for m in models}

    for model in models:
        print(f"\n=== Model: {model} ({args.device}) ===")
        for dom, slug, audio, kind, ref in items:
            out_srt = out_dir / f"{model}__{slug}.srt"
            tr_json = out_srt.with_suffix(".transcripts.json")
            audio_s, asr_s = run_subthx(audio, model, args.device, out_srt, force=args.force)
            speeds[model][0] += audio_s
            speeds[model][1] += asr_s
            if kind == "clipped":
                ed, ch, ked, kch = eval_clipped(ref, tr_json)
            elif kind == "fulltext":
                ed, ch, ked, kch = eval_fulltext(ref, tr_json)
            else:
                ed, ch, ked, kch = eval_masked(ref, tr_json)
            dom_stats[model][dom][0] += ed
            dom_stats[model][dom][1] += ch
            dom_kana_stats[model][dom][0] += ked
            dom_kana_stats[model][dom][1] += kch
            cer = ed / max(ch, 1) * 100.0
            kcer = ked / max(kch, 1) * 100.0
            item_cers[model][slug] = cer
            rtfx = audio_s / max(asr_s, 1e-6)
            print(f"  [{dom:<11}] {slug:<18}: CER {cer:5.2f}% | Kana {kcer:5.2f}% ({ed}/{ch} chars) | ASR {asr_s:5.2f}s ({rtfx:6.0f}x)")

    # Evaluate YouTube auto-captions baseline on ALL 4 YouTube sources
    yt1_ref_txt = "".join(t for _, _, t in [c for c in parse_srt_clean(YT1_SRT) if "字幕" not in c[2] and "校正" not in c[2] and "翻訳" not in c[2]])
    yt_auto_sources = [
        ("yt_tedx_17m", yt1_ref_txt, YT1_AUTO, None),
        ("yt_vlog_19m", YT2_TXT.read_text(encoding="utf-8") if YT2_TXT.exists() else "", YT2_AUTO, None),
        ("yt_hololive_10m", YT3_TXT.read_text(encoding="utf-8") if YT3_TXT.exists() else "", YT3_AUTO, None),
        ("yt_talkshow_15m", YT4_TXT.read_text(encoding="utf-8") if YT4_TXT.exists() else "", YT4_AUTO, YT4_SECONDS),
    ]
    yt_auto_ed = yt_auto_ch = yt_auto_ked = yt_auto_kch = 0
    yt_auto_items = {}
    for slug, ref_str, auto_srt, max_s in yt_auto_sources:
        if ref_str and auto_srt.exists():
            ed, ch, ked, kch = eval_srt_vs_fulltext(ref_str, auto_srt, max_s)
            yt_auto_ed += ed
            yt_auto_ch += ch
            yt_auto_ked += ked
            yt_auto_kch += kch
            yt_auto_items[slug] = ed / max(ch, 1) * 100.0
    yt_auto_cer = yt_auto_ed / max(yt_auto_ch, 1) * 100.0 if yt_auto_ch else None
    yt_auto_kcer = yt_auto_ked / max(yt_auto_kch, 1) * 100.0 if yt_auto_kch else None

    # Build Markdown report
    lines = [
        f"# Japanese ASR Benchmark ({args.device})",
        "",
        f"Dataset (~6.4 hours across 5 domains, {len(items)} sources; official/book/human-checked ground truth):",
        "- **Studio**: 297 JLPT Tango N1-N5 narrator sentences (~29 min)",
        "- **Anime**: 349 human-mined `subs2srs` anime clips (~30 min) + *Oroka na Tenshi* EP01 (24 min) + *Sousou no Frieren* EP23 (24 min) + *Majo to Yajuu* EP07 (24 min) + *Maboroshi* (first 40 min, Netflix CC)",
        "- **Drama (2 titles)**: *Kujaku no Dance* EP02 (45 min) + *Anata no Ban Desu* EP05 (45 min, TV CC)",
        "- **Audiobook (3 uncontaminated 2026 releases)**: *盤上の向日葵（上）* (35 min) + *死亡遊戯で飯を食う。4* (35 min) + *さようなら、私たちに優しくなかった、すべての人々* (35 min)",
        "- **YouTube (4 genres, 61 min)**: *TEDxKobeSalon* `c5cEmBG5bb0` (17 min, volunteer JP CC) + *10円ゴミ屋敷内見 vlog* `VQLwZkh4OO8` (19 min, hand-verified verbatim GT) + *Hololive AZKi & Riona* `bA20RgnMyuk` (10 min, hand-verified verbatim GT) + *あのちゃん & 三宅香帆 talk show* `yr9cYwx6VmQ` (first 15 min, hand-verified verbatim GT)",
        "",
        "Cleaning: HTML/ASS tags, speaker/SFX/furigana parens, CC markers (`＜＞《》➡→←`), and music lines (`♪♫`) stripped; 4-line rolling CC deduplication; `～/〜/~ -> ー`; hypothesis masked to active subtitle intervals (±2 s) so OP/ED songs are excluded. **Kana CER** converts both reference and hypothesis to hiragana via `pykakasi` before edit distance (removes homophone/kanji-choice penalties).",
        "",
        "## Summary by Domain (CER %, lower is better)",
        "",
        "| Model | " + " | ".join(domains) + " | Macro Avg | Kana Avg | ASR RTFx |",
        "|---|" + "|".join(["---:"] * (len(domains) + 3)) + "|",
    ]
    ranked = []
    for model in models:
        dcers = [dom_stats[model][d][0] / max(dom_stats[model][d][1], 1) * 100.0 for d in domains]
        dkcers = [dom_kana_stats[model][d][0] / max(dom_kana_stats[model][d][1], 1) * 100.0 for d in domains]
        avg = sum(dcers) / len(dcers)
        kavg = sum(dkcers) / len(dkcers)
        rtfx = speeds[model][0] / max(speeds[model][1], 1e-6)
        ranked.append((avg, model, dcers, dkcers, kavg, rtfx))
    for avg, model, dcers, dkcers, kavg, rtfx in sorted(ranked):
        lines.append(f"| `{model}` | " + " | ".join(f"{c:.2f}%" for c in dcers) + f" | **{avg:.2f}%** | **{kavg:.2f}%** | {rtfx:.0f}x |")
    if yt_auto_cer is not None:
        lines.append(f"| `youtube-auto` *(all 4 YT)* | — | — | — | — | {yt_auto_cer:.2f}% | — | — | — |")

    lines += [
        "",
        "## Kana CER by Domain (%, lower is better)",
        "",
        "| Model | " + " | ".join(domains) + " | Kana Avg |",
        "|---|" + "|".join(["---:"] * (len(domains) + 1)) + "|",
    ]
    for avg, model, dcers, dkcers, kavg, rtfx in sorted(ranked):
        lines.append(f"| `{model}` | " + " | ".join(f"{c:.2f}%" for c in dkcers) + f" | **{kavg:.2f}%** |")
    if yt_auto_kcer is not None:
        lines.append(f"| `youtube-auto` *(all 4 YT)* | — | — | — | — | {yt_auto_kcer:.2f}% | — |")

    slugs = [it[1] for it in items]
    lines += [
        "",
        "## Per-Source Breakdown (CER %)",
        "",
        "| Model | " + " | ".join(slugs) + " |",
        "|---|" + "|".join(["---:"] * len(slugs)) + "|",
    ]
    for _, model, _, _, _, _ in sorted(ranked):
        lines.append(f"| `{model}` | " + " | ".join(f"{item_cers[model][s]:.2f}%" for s in slugs) + " |")
    if yt_auto_items:
        lines.append(f"| `youtube-auto` | " + " | ".join(f"{yt_auto_items[s]:.2f}%" if s in yt_auto_items else "—" for s in slugs) + " |")

    report = "\n".join(lines) + "\n"
    print("\n" + report)
    (WORK / "results.md").write_text(report, encoding="utf-8")
    out_doc = ROOT / "docs" / "benchmarks" / "ja-models-2026-12-06.md"
    out_doc.parent.mkdir(parents=True, exist_ok=True)
    out_doc.write_text(report, encoding="utf-8")
    print(f"Saved report to {out_doc}")


if __name__ == "__main__":
    main()
