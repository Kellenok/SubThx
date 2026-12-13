-- SubThx mpv plugin: full-file subtitle generation, subtitle retiming, and live
-- streaming transcription via a local `subthx serve` server.
--
-- Install:
--   Copy `subthx.lua`  -> <mpv config>/scripts/subthx.lua
--   Copy `subthx.conf` -> <mpv config>/script-opts/subthx.conf  (optional)
--
-- Default hotkey: Ctrl+t (opens native mpv `mp.input.select` menu)
--
-- Requirements:
--   - Running `subthx serve` (default http://127.0.0.1:7865)
--   - `curl` (built-in on Windows 10/11, Linux, macOS)
--   - `ffmpeg` & `ffprobe` in PATH (needed for Live mode audio extraction)

local mp = require "mp"
local utils = require "mp.utils"
local options = require "mp.options"
local ok_input, input = pcall(require, "mp.input")

-- ---------------------------------------------------------------------------
-- 1. Config (script-opts/subthx.conf)
-- ---------------------------------------------------------------------------
local opts = {
    server_url = "http://127.0.0.1:7865",
    token = "",              -- optional Bearer token if `subthx serve --token` is used
    language = "",           -- ISO 639-1 (e.g. "ja", "en"); empty = server model's default
    hotkey = "Ctrl+t",
    chunk_sec = 25,          -- length of one live chunk in seconds
    lookahead_sec = 30,      -- keep live subtitles buffered this far ahead of time-pos
    overlap_sec = 3,         -- overlap between consecutive live chunks
    autostart_live = false,  -- automatically start live mode on streams/torrents
    save_srt = false,        -- save full-file / retimed .srt next to local video
    ffmpeg = "ffmpeg",
    ffprobe = "ffprobe",
    curl = "curl",
}
options.read_options(opts, "subthx")

local IS_WIN = package.config:sub(1, 1) == "\\"
local PID = utils.getpid and tostring(utils.getpid()) or tostring(math.random(100000, 999999))
local TMP_DIR = os.getenv("TEMP") or os.getenv("TMP") or os.getenv("TMPDIR") or "/tmp"

local function join_path(a, b)
    local sep = IS_WIN and "\\" or "/"
    if a:sub(-1) == "/" or a:sub(-1) == "\\" then return a .. b end
    return a .. sep .. b
end

local function tmp_path(name)
    return join_path(TMP_DIR, "subthx_" .. PID .. "_" .. name)
end

-- ---------------------------------------------------------------------------
-- 2. State
-- ---------------------------------------------------------------------------
local state = {
    live_enabled = false,
    busy = false,
    cursor = 0,
    done_ranges = {},        -- { {a, b}, ... }
    cues = {},               -- sorted { {start=s, stop=e, text=t}, ... }
    sid = nil,
    srt_path = nil,
    needs_reload = false,
    loaded_end = 0,          -- max cue.stop currently loaded in mpv track
    gen = 0,                 -- incremented on seek / file change / cancel
    seek_wait_until = 0,
    dump_cache_failed = false,
    temp_files = {},
    active_job_id = nil,
}

local function osd(msg, sec)
    mp.osd_message("SubThx: " .. msg, sec or 3)
end

local function track_temp(name)
    local p = tmp_path(name)
    state.temp_files[p] = true
    return p
end

local function cleanup_temps()
    for p, _ in pairs(state.temp_files) do
        os.remove(p)
    end
    state.temp_files = {}
end

local function is_local_file(path)
    if not path or path == "" then return false end
    if path:match("^[%a][%w%+%-%.]*://") or path:match("^edl://") then
        return false
    end
    local info = utils.file_info(path)
    return info ~= nil and info.is_file
end

local function abs_local_path(path)
    if not path then return nil end
    if IS_WIN and path:match("^[%a]:[\\/]") then return path end
    if not IS_WIN and path:sub(1, 1) == "/" then return path end
    local wd = mp.get_property("working-directory") or ""
    if wd == "" then return path end
    return join_path(wd, path)
end

local function write_file(path, content)
    local f, err = io.open(path, "wb")
    if not f then return false, err end
    f:write(content)
    f:close()
    return true
end

local function read_file(path)
    local f = io.open(path, "rb")
    if not f then return nil end
    local s = f:read("*a")
    f:close()
    return s
end

-- ---------------------------------------------------------------------------
-- 3. SRT formatting & parsing
-- ---------------------------------------------------------------------------
local function fmt_srt_time(sec)
    if sec < 0 then sec = 0 end
    local ms = math.floor(sec * 1000 + 0.5)
    local h = math.floor(ms / 3600000); ms = ms % 3600000
    local m = math.floor(ms / 60000); ms = ms % 60000
    local s = math.floor(ms / 1000); ms = ms % 1000
    return string.format("%02d:%02d:%02d,%03d", h, m, s, ms)
end

local function parse_srt_time(h, m, s, ms)
    return tonumber(h) * 3600 + tonumber(m) * 60 + tonumber(s) + tonumber(ms) / 1000
end

local function parse_srt(srt_text)
    local out = {}
    if not srt_text or srt_text == "" then return out end
    srt_text = srt_text:gsub("\r\n", "\n"):gsub("\r", "\n")
    -- strip UTF-8 BOM if present
    srt_text = srt_text:gsub("^\239\187\191", "")
    for block in (srt_text .. "\n\n"):gmatch("(.-)\n\n+") do
        local lines = {}
        for line in block:gmatch("[^\n]+") do
            table.insert(lines, line)
        end
        local ts_idx = nil
        local s_sec, e_sec
        for i, l in ipairs(lines) do
            local h1, m1, s1, ms1, h2, m2, s2, ms2 =
                l:match("(%d+):(%d+):(%d+)[,%.,](%d+)%s*%-%->%s*(%d+):(%d+):(%d+)[,%.,](%d+)")
            if h1 then
                s_sec = parse_srt_time(h1, m1, s1, ms1)
                e_sec = parse_srt_time(h2, m2, s2, ms2)
                ts_idx = i
                break
            end
        end
        if ts_idx and ts_idx < #lines then
            local text_lines = {}
            for i = ts_idx + 1, #lines do
                table.insert(text_lines, lines[i])
            end
            local txt = table.concat(text_lines, "\n"):gsub("^%s+", ""):gsub("%s+$", "")
            if txt ~= "" and e_sec > s_sec then
                table.insert(out, { start = s_sec, stop = e_sec, text = txt })
            end
        end
    end
    return out
end

local function render_srt(cues)
    local buf = {}
    for i, c in ipairs(cues) do
        table.insert(buf, string.format("%d\n%s --> %s\n%s\n", i, fmt_srt_time(c.start), fmt_srt_time(c.stop), c.text))
    end
    return table.concat(buf, "\n")
end

-- ---------------------------------------------------------------------------
-- 4. Range & cue merging helpers
-- ---------------------------------------------------------------------------
local function mark_done(a, b)
    if b <= a then return end
    table.insert(state.done_ranges, { a, b })
    table.sort(state.done_ranges, function(x, y) return x[1] < y[1] end)
    local merged = {}
    for _, r in ipairs(state.done_ranges) do
        local last = merged[#merged]
        if last and r[1] <= last[2] + 0.5 then
            if r[2] > last[2] then last[2] = r[2] end
        else
            table.insert(merged, { r[1], r[2] })
        end
    end
    state.done_ranges = merged
end

local function advance_past_done(t)
    for _, r in ipairs(state.done_ranges) do
        if t >= r[1] - 0.5 and t < r[2] then
            t = r[2]
        end
    end
    return t
end

local function merge_cues(new_cues, offset_sec)
    local added = 0
    local last_end = nil
    for _, c in ipairs(new_cues) do
        local s = c.start + offset_sec
        local e = c.stop + offset_sec
        -- skip duplicates/overlaps with existing cues
        local dup = false
        for _, ex in ipairs(state.cues) do
            local ov = math.min(e, ex.stop) - math.max(s, ex.start)
            local dur = math.min(e - s, ex.stop - ex.start)
            if ov > 0 and dur > 0 and (ov / dur > 0.45 or (math.abs(s - ex.start) < 0.4 and ex.text == c.text)) then
                dup = true
                break
            end
        end
        if not dup then
            table.insert(state.cues, { start = s, stop = e, text = c.text })
            added = added + 1
        end
        if not last_end or e > last_end then last_end = e end
    end
    if added > 0 then
        table.sort(state.cues, function(a, b) return a.start < b.start end)
    end
    return added, last_end
end

-- ---------------------------------------------------------------------------
-- 5. Non-flickering subtitle track updater
-- ---------------------------------------------------------------------------
local function find_sid_by_path(path)
    local tracks = mp.get_property_native("track-list") or {}
    for _, tr in ipairs(tracks) do
        if tr.type == "sub" and tr["external-filename"] == path then
            return tr.id
        end
    end
    return nil
end

local function do_reload_now()
    if not state.needs_reload or not state.sid then return end
    state.needs_reload = false
    mp.commandv("sub-reload", tostring(state.sid))
    if #state.cues > 0 then
        state.loaded_end = state.cues[#state.cues].stop
    end
end

local function sync_subtitles()
    if #state.cues == 0 then return end
    if not state.srt_path then
        state.srt_path = track_temp("live_" .. state.gen .. ".srt")
    end
    local ok = write_file(state.srt_path, render_srt(state.cues))
    if not ok then return end

    if not state.sid or not find_sid_by_path(state.srt_path) then
        mp.commandv("sub-add", state.srt_path, "select", "SubThx Live")
        state.sid = find_sid_by_path(state.srt_path) or mp.get_property_number("sid")
        state.loaded_end = state.cues[#state.cues].stop
        state.needs_reload = false
    else
        state.needs_reload = true
        -- if currently silent, reload immediately
        local cur_text = mp.get_property("sub-text") or ""
        if cur_text == "" then
            do_reload_now()
        end
    end
end

mp.observe_property("sub-text", "string", function(_, val)
    if not state.needs_reload then return end
    local paused = mp.get_property_bool("pause")
    if (not val or val == "") and not paused then
        do_reload_now()
        return
    end
    -- safety: if playback is within 3s of the end of loaded cues, reload on cue change
    local pos = mp.get_property_number("time-pos") or 0
    if state.loaded_end > 0 and (state.loaded_end - pos) < 3.0 then
        do_reload_now()
    end
end)

-- ---------------------------------------------------------------------------
-- 6. Subprocess helpers (async)
-- ---------------------------------------------------------------------------
local function run_async(args, cb)
    return mp.command_native_async({
        name = "subprocess",
        args = args,
        capture_stdout = true,
        capture_stderr = true,
        playback_only = false,
    }, function(success, res, err)
        if not success then
            cb(-1, "", err or "subprocess failed")
        else
            cb(res.status or -1, res.stdout or "", res.stderr or "")
        end
    end)
end

local function curl_base_args()
    local a = { opts.curl, "-sS", "--fail-with-body" }
    if opts.token and opts.token ~= "" then
        table.insert(a, "-H")
        table.insert(a, "Authorization: Bearer " .. opts.token)
    end
    return a
end

-- ---------------------------------------------------------------------------
-- 7. Live mode: extract chunk (dump-cache -> ffmpeg -> fallback) -> SubThx
-- ---------------------------------------------------------------------------
local function transcribe_wav_chunk(wav_path, actual_start, chunk_end, gen, is_live_fallback)
    local winfo = utils.file_info(wav_path)
    local wav_dur = (winfo and winfo.size and winfo.size > 44) and ((winfo.size - 44) / 32000.0) or (chunk_end - actual_start)
    local actual_end = math.min(chunk_end, actual_start + wav_dur)
    local url = opts.server_url:gsub("/+$", "") .. "/v1/audio/transcriptions"
    local args = curl_base_args()
    table.insert(args, "-X"); table.insert(args, "POST")
    table.insert(args, "-F"); table.insert(args, "file=@" .. wav_path)
    table.insert(args, "-F"); table.insert(args, "response_format=srt")
    if opts.language and opts.language ~= "" then
        table.insert(args, "-F"); table.insert(args, "language=" .. opts.language)
    end
    table.insert(args, url)

    run_async(args, function(status, stdout, stderr)
        os.remove(wav_path)
        if gen ~= state.gen or not state.live_enabled then
            state.busy = false
            return
        end
        state.busy = false
        if status ~= 0 then
            local msg = (stderr ~= "" and stderr or stdout):gsub("%s+", " "):sub(1, 120)
            osd("server error (" .. msg .. ")", 4)
            return
        end
        local parsed = parse_srt(stdout)
        local offset = actual_start
        if is_live_fallback and #parsed > 0 then
            -- If cues still landed in the past relative to current live time-pos, shift to now.
            local now_pos = mp.get_property_number("time-pos")
            if now_pos and (actual_start + parsed[#parsed].stop) < (now_pos - 0.5) then
                offset = now_pos - parsed[1].start
                actual_end = now_pos
            end
        end
        local _, last_end = merge_cues(parsed, offset)
        if is_live_fallback then
            state.cursor = math.max(state.cursor, last_end or actual_end)
            sync_subtitles()
            return
        end
        -- Advance cursor to end of last completed cue (or actual_end - overlap_sec)
        -- and mark done only up to next_cursor so phrases cut at chunk end are retried cleanly.
        local next_cursor = actual_end - opts.overlap_sec
        if last_end and last_end > actual_start + 1.0 and last_end < actual_end - 0.5 then
            next_cursor = last_end
        end
        if next_cursor <= actual_start + 1.0 then
            next_cursor = actual_end
        end
        mark_done(actual_start, next_cursor)
        state.cursor = advance_past_done(next_cursor)
        sync_subtitles()
    end)
end

local fallback_ffmpeg_extract

local function probe_start_time_and_convert(mkv_path, t0, t1, gen)
    local wav_path = track_temp("chunk_" .. gen .. "_" .. math.floor(t0) .. ".wav")
    -- Probe exact first audio packet PTS so keyframe shift from dump-cache is compensated
    run_async({
        opts.ffprobe, "-v", "error",
        "-select_streams", "a:0",
        "-read_intervals", "%+#1",
        "-show_entries", "packet=pts_time",
        "-of", "default=nw=1:nk=1",
        mkv_path,
    }, function(p_status, p_out)
        if gen ~= state.gen or not state.live_enabled then
            os.remove(mkv_path)
            state.busy = false
            return
        end
        local actual_start = t0
        if p_status == 0 then
            local v = tonumber((p_out or ""):match("[%-%d%.]+"))
            if v then
                -- mpv time-pos is (packet PTS - demuxer-start-time); compensate on HLS/TS streams
                local dstart = mp.get_property_number("demuxer-start-time") or 0
                local rel = v - dstart
                if rel >= 0 and math.abs(rel - t0) < 15 then
                    actual_start = rel
                elseif v >= 0 and math.abs(v - t0) < 15 then
                    actual_start = v
                end
            end
        end
        run_async({
            opts.ffmpeg, "-y", "-v", "error",
            "-err_detect", "ignore_err",
            "-i", mkv_path,
            "-map", "0:a:0",
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            wav_path,
        }, function(f_status, _, f_err)
            os.remove(mkv_path)
            if gen ~= state.gen or not state.live_enabled then
                os.remove(wav_path)
                state.busy = false
                return
            end
            local winfo = utils.file_info(wav_path)
            local min_bytes = 16000
            if f_status ~= 0 or not winfo or not winfo.size or winfo.size < min_bytes then
                os.remove(wav_path)
                -- Remember dump-cache failed on this stream so subsequent chunks skip it
                state.dump_cache_failed = true
                fallback_ffmpeg_extract(t0, t1, gen)
                return
            end
            transcribe_wav_chunk(wav_path, actual_start, t1, gen)
        end)
    end)
end

local function parse_edl_urls(edl)
    local urls = {}
    local i = 7 -- after "edl://"
    local n = #edl
    while i <= n do
        -- Length-prefixed token: %<len>%<bytes> (handles URLs containing commas/semicolons)
        local len_s, next_i = edl:match("^%%(%d+)%%()", i)
        if len_s then
            local len = tonumber(len_s)
            local tok = edl:sub(next_i, next_i + len - 1)
            if tok:match("^https?://") then
                table.insert(urls, tok)
            end
            i = next_i + len
            -- skip trailing separator or params until next ';'
            local semi = edl:find(";", i, true)
            if not semi then break end
            i = semi + 1
        else
            local semi = edl:find(";", i, true)
            local part = semi and edl:sub(i, semi - 1) or edl:sub(i)
            if part:match("^https?://") then
                local u = part:match("^(https?://[^,]+)")
                if u then table.insert(urls, u) end
            end
            if not semi then break end
            i = semi + 1
        end
    end
    return urls
end

local function resolve_ffmpeg_audio_input()
    -- 1. Separate audio track (--audio-file or YouTube ytdl_hook audio stream)
    local ext_audio = mp.get_property("current-tracks/audio/external-filename")
    if ext_audio and ext_audio ~= "" then
        if is_local_file(ext_audio) then
            return abs_local_path(ext_audio), true
        elseif ext_audio:match("^https?://") then
            return ext_audio, true
        end
    end
    -- 2. Resolved stream URL (e.g. ytdl_hook EDL or direct HTTP stream)
    local stream_fn = mp.get_property("stream-open-filename") or ""
    if stream_fn:match("^edl://") then
        local urls = parse_edl_urls(stream_fn)
        if #urls > 0 then
            -- Multiple URLs: last one is audio-only; single URL: muxed HLS/video stream
            return urls[#urls], (#urls > 1)
        end
    elseif stream_fn:match("^https?://") then
        return stream_fn, false
    end
    -- 3. Default: mpv path (local file or direct URL)
    local path = mp.get_property("path")
    if not path or path == "" then return nil, false end
    return is_local_file(path) and abs_local_path(path) or path, false
end

local function is_live_hls(url_or_path)
    if is_local_file(url_or_path) then return false end
    local duration = mp.get_property_number("duration")
    if not duration or duration <= 0 then return true end
    if mp.get_property_bool("seekable") == false then return true end
    local sfn = mp.get_property("stream-open-filename") or ""
    if sfn:match("%.m3u8") or sfn:match("manifest%.googlevideo%.com") then return true end
    if url_or_path and (url_or_path:match("%.m3u8") or url_or_path:match("manifest%.googlevideo%.com")) then return true end
    return false
end

fallback_ffmpeg_extract = function(t0, t1, gen)
    local input_url, is_audio_only = resolve_ffmpeg_audio_input()
    if not input_url then
        state.busy = false
        return
    end
    local is_live_stream = is_live_hls(input_url)
    local wav_path = track_temp("chunk_" .. gen .. "_" .. math.floor(t0) .. ".wav")
    local dur = math.max(1, t1 - t0)
    local args = { opts.ffmpeg, "-y", "-v", "error" }
    if input_url:match("^https?://") then
        local ua = mp.get_property("user-agent")
        if ua and ua ~= "" then
            table.insert(args, "-user_agent"); table.insert(args, ua)
        end
        local hdrs = {}
        local ref = mp.get_property("referrer")
        if ref and ref ~= "" then
            table.insert(hdrs, "Referer: " .. ref)
        end
        local fields = mp.get_property_native("http-header-fields")
        if type(fields) == "table" then
            for _, f in ipairs(fields) do
                if type(f) == "string" and f ~= "" then
                    table.insert(hdrs, f)
                end
            end
        end
        if #hdrs > 0 then
            table.insert(args, "-headers"); table.insert(args, table.concat(hdrs, "\r\n") .. "\r\n")
        end
    end
    local live_start = t0
    if is_live_stream then
        -- Live HLS/broadcast streams start at the live edge (which in mpv's timeline is
        -- demuxer-cache-time, ~10-15s ahead of time-pos). Capture from the newest HLS segment
        -- and anchor cue timestamps to demuxer-cache-time so they arrive BEFORE mpv plays them.
        local cache_edge = mp.get_property_number("demuxer-cache-time")
        if cache_edge and cache_edge > t0 then
            live_start = math.max(t0, cache_edge - 2.0)
        end
        table.insert(args, "-live_start_index"); table.insert(args, "-1")
        table.insert(args, "-i"); table.insert(args, input_url)
        table.insert(args, "-t"); table.insert(args, string.format("%.3f", math.min(dur, 6)))
    else
        -- Single input -ss is sample-accurate in modern ffmpeg and avoids
        -- double-shift drift from DASH/fMP4 keyframe & start_time offsets.
        table.insert(args, "-ss"); table.insert(args, string.format("%.3f", t0))
        table.insert(args, "-i"); table.insert(args, input_url)
        table.insert(args, "-t"); table.insert(args, string.format("%.3f", dur))
    end
    if not is_audio_only then
        local ff_idx = mp.get_property_number("current-tracks/audio/ff-index")
        if ff_idx and not is_live_stream then
            table.insert(args, "-map")
            table.insert(args, "0:" .. tostring(ff_idx))
        else
            table.insert(args, "-map")
            table.insert(args, "0:a:0")
        end
    end
    table.insert(args, "-vn")
    table.insert(args, "-ac"); table.insert(args, "1")
    table.insert(args, "-ar"); table.insert(args, "16000")
    table.insert(args, "-c:a"); table.insert(args, "pcm_s16le")
    table.insert(args, wav_path)

    run_async(args, function(status, _, stderr)
        if gen ~= state.gen or not state.live_enabled then
            os.remove(wav_path)
            state.busy = false
            return
        end
        if status ~= 0 then
            os.remove(wav_path)
            state.busy = false
            osd("audio extract failed: " .. (stderr or ""):sub(1, 80), 4)
            return
        end
        local c_end = is_live_stream and (live_start + math.min(dur, 6)) or t1
        transcribe_wav_chunk(wav_path, live_start, c_end, gen, is_live_stream)
    end)
end

local function extract_next_chunk()
    if state.busy or not state.live_enabled then return end
    local now = mp.get_time()
    if now < state.seek_wait_until then return end

    local pos = mp.get_property_number("time-pos")
    if not pos then return end
    local duration = mp.get_property_number("duration")
    local path = mp.get_property("path") or ""
    local is_live_stream = is_live_hls(path)

    state.cursor = advance_past_done(math.max(state.cursor, pos))
    if not is_live_stream and duration and duration > 0 and state.cursor >= duration - 0.5 then return end
    if (state.cursor - pos) >= opts.lookahead_sec then return end

    local t0 = state.cursor
    local step = is_live_stream and math.min(opts.chunk_sec, 10) or opts.chunk_sec
    local t1 = t0 + step
    if not is_live_stream and duration and duration > 0 and t1 > duration then t1 = duration end
    if t1 - t0 < 1.0 then return end

    -- Wait for demuxer cache on network streams/torrents and live HLS streams (when dump-cache works)
    if not is_local_file(path) then
        local cache_end = mp.get_property_number("demuxer-cache-time")
        if not is_live_stream then
            if cache_end and cache_end < t0 + 5.0 then
                return
            end
            if cache_end and cache_end < t1 then
                t1 = math.max(t0 + 5.0, cache_end - 0.5)
            end
        elseif not state.dump_cache_failed and cache_end then
            if cache_end < t0 + 4.0 then
                return
            end
            if cache_end < t1 then
                t1 = math.max(t0 + 3.5, cache_end - 0.5)
            end
        end
    end

    state.busy = true
    local gen = state.gen
    -- For local files or streams where dump-cache already failed, extract directly via ffmpeg.
    -- Always try dump-cache first on network streams (including YouTube edl:// VOD & Live HLS)
    -- so we read the exact buffered packets from mpv's RAM cache with zero live-edge drift.
    if is_local_file(path) or state.dump_cache_failed then
        fallback_ffmpeg_extract(t0, t1, gen)
        return
    end
    local dump_path = track_temp("dump_" .. gen .. "_" .. math.floor(t0) .. ".nut")
    mp.command_native_async({ "dump-cache", t0, t1, dump_path }, function(success)
        if gen ~= state.gen or not state.live_enabled then
            os.remove(dump_path)
            state.busy = false
            return
        end
        local info = utils.file_info(dump_path)
        if success and info and info.size and info.size > 1024 then
            probe_start_time_and_convert(dump_path, t0, t1, gen)
        else
            os.remove(dump_path)
            state.dump_cache_failed = true
            fallback_ffmpeg_extract(t0, t1, gen)
        end
    end)
end

-- ---------------------------------------------------------------------------
-- 8. Full-file Gen & Retime (via POST /v1/jobs?wait=true&format=srt)
-- ---------------------------------------------------------------------------
local function current_sub_source(video_path)
    local sid = mp.get_property_number("sid")
    if not sid then return nil, "no subtitle track selected" end
    local tracks = mp.get_property_native("track-list") or {}
    for _, tr in ipairs(tracks) do
        if tr.type == "sub" and tr.id == sid then
            if tr.external and tr["external-filename"] then
                local ext_path = abs_local_path(tr["external-filename"])
                if is_local_file(ext_path) then
                    return ext_path, tr.title or ext_path
                end
                return nil, "external subtitle is not a local file"
            else
                -- Embedded subtitle track: SubThx retimes the video's embedded track when text == video
                return video_path, tr.title or ("embedded #" .. tostring(sid))
            end
        end
    end
    return nil, "no subtitle track selected"
end

local function run_full_job(mode, word_timestamps)
    local raw_path = mp.get_property("path")
    if not is_local_file(raw_path) then
        if mode == "sync" then
            osd("retime requires a local video file", 4)
        else
            osd("full-file gen requires a local file — use Live mode for streams", 4)
        end
        return
    end
    local video_path = abs_local_path(raw_path)
    local payload = {
        mode = mode,
        audio = video_path,
        write = opts.save_srt,
        overwrite = true,
        word_timestamps = word_timestamps and true or false,
    }
    if opts.language and opts.language ~= "" then
        payload.language = opts.language
    end
    if mode == "sync" then
        local sub_src, label_or_err = current_sub_source(video_path)
        if not sub_src then
            osd("retime: " .. label_or_err, 4)
            return
        end
        payload.text = sub_src
        osd("retiming (" .. label_or_err .. ")...", 10)
    else
        osd(word_timestamps and "generating word-level subtitles..." or "generating subtitles...", 10)
    end

    -- Stop live mode if it was running
    state.live_enabled = false
    state.gen = state.gen + 1
    local gen = state.gen

    local req_path = track_temp("job_" .. gen .. ".json")
    local json_body = utils.format_json(payload)
    if not write_file(req_path, json_body) then
        osd("failed to write request temp file", 4)
        return
    end

    local url = opts.server_url:gsub("/+$", "") .. "/v1/jobs?wait=true&format=srt"
    local args = curl_base_args()
    table.insert(args, "-X"); table.insert(args, "POST")
    table.insert(args, "-H"); table.insert(args, "Content-Type: application/json; charset=utf-8")
    table.insert(args, "--data-binary"); table.insert(args, "@" .. req_path)
    table.insert(args, url)

    run_async(args, function(status, stdout, stderr)
        os.remove(req_path)
        if gen ~= state.gen then return end
        if status ~= 0 then
            local msg = (stderr ~= "" and stderr or stdout):gsub("%s+", " "):sub(1, 140)
            osd("failed: " .. msg, 5)
            return
        end
        if not stdout or stdout:gsub("%s+", "") == "" then
            osd("no speech detected", 4)
            return
        end
        local out_srt = track_temp((mode == "sync" and "retimed_" or "gen_") .. gen .. ".srt")
        if not write_file(out_srt, stdout) then
            osd("failed to write temp srt", 4)
            return
        end
        local title = mode == "sync" and "SubThx Retimed" or "SubThx"
        mp.commandv("sub-add", out_srt, "select", title)
        osd(mode == "sync" and "retimed subtitles loaded" or "subtitles ready", 3)
    end)
end

-- ---------------------------------------------------------------------------
-- 9. Live controls & native mpv menu (`mp.input.select`)
-- ---------------------------------------------------------------------------
local function start_live()
    state.gen = state.gen + 1
    state.live_enabled = true
    state.busy = false
    state.cursor = mp.get_property_number("time-pos") or 0
    state.seek_wait_until = 0
    osd("Live ON (buffering...)", 2.5)
    extract_next_chunk()
end

local function stop_live()
    state.live_enabled = false
    state.gen = state.gen + 1
    state.busy = false
    osd("Live OFF", 2)
end

local function save_live_srt()
    if #state.cues == 0 then
        osd("no live subtitles collected yet", 3)
        return
    end
    local raw_path = mp.get_property("path")
    if not is_local_file(raw_path) then
        osd("saved to " .. (state.srt_path or TMP_DIR), 4)
        return
    end
    local abs = abs_local_path(raw_path)
    local out = abs:gsub("%.[^%.\\/]+$", "") .. ".srt"
    if write_file(out, render_srt(state.cues)) then
        osd("saved " .. out, 4)
    else
        osd("failed to save " .. out, 4)
    end
end

local function open_menu()
    local raw_path = mp.get_property("path")
    if not raw_path or raw_path == "" then
        osd("no video loaded", 2)
        return
    end
    local is_local = is_local_file(raw_path)
    local actions = {}
    local items = {}

    local function add(label, fn)
        table.insert(items, label)
        table.insert(actions, fn)
    end

    if state.live_enabled then
        local pos = mp.get_property_number("time-pos") or 0
        local ahead = math.max(0, math.floor(state.cursor - pos))
        add("Stop Live subtitles (buffered +" .. ahead .. "s)", stop_live)
        if #state.cues > 0 then
            add("Save collected Live subtitles (.srt)", save_live_srt)
        end
    else
        if is_local then
            add("Generate subtitles (full file)", function() run_full_job("gen", false) end)
            local sub_src, sub_label = current_sub_source(abs_local_path(raw_path))
            if sub_src then
                add("Retime current subtitles (" .. sub_label .. ")", function() run_full_job("sync", false) end)
            else
                add("Retime current subtitles (none selected)", function() osd("select a subtitle track first", 3) end)
            end
            add("Start Live subtitles (chunked)", start_live)
            add("Generate word-level subtitles", function() run_full_job("gen", true) end)
        else
            add("Start Live subtitles (stream)", start_live)
            add("Retime subtitles (local files only)", function() osd("retime requires a local file", 3) end)
        end
    end

    if ok_input and input and input.select then
        input.select({
            prompt = "SubThx:",
            items = items,
            default_item = 1,
            submit = function(id)
                if id and actions[id] then
                    actions[id]()
                end
            end,
        })
    else
        -- Fallback for older mpv (< 0.38) without mp.input.select
        if state.live_enabled then
            stop_live()
        elseif is_local then
            run_full_job("gen", false)
        else
            start_live()
        end
    end
end

-- ---------------------------------------------------------------------------
-- 10. mpv events & timer
-- ---------------------------------------------------------------------------
mp.add_periodic_timer(1.0, function()
    if state.live_enabled then
        extract_next_chunk()
    end
end)

mp.register_event("seek", function()
    if not state.live_enabled then return end
    state.gen = state.gen + 1
    state.busy = false
    local pos = mp.get_property_number("time-pos") or 0
    state.cursor = advance_past_done(pos)
    state.seek_wait_until = mp.get_time() + 0.5
end)

local function reset_state()
    state.live_enabled = false
    state.busy = false
    state.gen = state.gen + 1
    state.cursor = 0
    state.done_ranges = {}
    state.cues = {}
    state.sid = nil
    state.srt_path = nil
    state.needs_reload = false
    state.loaded_end = 0
    state.seek_wait_until = 0
    state.dump_cache_failed = false
    cleanup_temps()
end

local last_aid = nil
mp.observe_property("aid", "number", function(_, val)
    if state.live_enabled and last_aid ~= nil and val ~= last_aid then
        state.gen = state.gen + 1
        state.busy = false
        state.done_ranges = {}
        state.cues = {}
        state.loaded_end = 0
        state.cursor = mp.get_property_number("time-pos") or 0
        state.seek_wait_until = mp.get_time() + 0.3
        osd("Live reset (audio track changed)", 2)
    end
    last_aid = val
end)

mp.register_event("end-file", reset_state)
mp.register_event("shutdown", cleanup_temps)

mp.register_event("file-loaded", function()
    reset_state()
    if opts.autostart_live then
        local path = mp.get_property("path") or ""
        if not is_local_file(path) then
            start_live()
        end
    end
end)

mp.add_key_binding(opts.hotkey, "subthx-menu", open_menu)
