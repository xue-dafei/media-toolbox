#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
media_toolbox.py - 音视频处理工具箱
功能:
  1. 视频无损拼接 (concat copy)
  2. 音频原格式无损提取 (单轨直出，多轨可选)
  3. AI 字幕生成 (口播模式 / 吉他弹唱与歌曲演唱双模式 -> SRT & FCPXML)
  4. 视频内封字幕提取 (单轨直出，多轨可选)
  5. 字幕自动同步校正 (VAD 互相关粗对齐 + ASR 语义检查点精修 -> SRT/ASS)
"""

import os
import re
import gc
import sys
import json
import math
import shlex
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from xml.dom import minidom
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

# 可选依赖检测（按需加载，保证基础音视频功能秒开）
try:
    import jieba
    jieba.setLogLevel(20)
    HAS_JIEBA = True
except ImportError:
    HAS_JIEBA = False

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from openai import OpenAI, BadRequestError
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

# 可选增强：MLX 加速的 Whisper（Apple Silicon），用于英文影视内容的语义检查点验证
try:
    import mlx_whisper
    HAS_MLX_WHISPER = True
except ImportError:
    HAS_MLX_WHISPER = False


# ==============================================================================
# 0. 插件化菜单注册中心（保留未来无限扩展空间）
# ==============================================================================

@dataclass
class MenuAction:
    key: str
    title: str
    description: str
    handler: Callable[[], None]


MENU_REGISTRY: Dict[str, MenuAction] = {}


def register_action(key: str, title: str, description: str = ""):
    """装饰器：将新功能自动注册到主菜单"""
    def decorator(func: Callable[[], None]):
        MENU_REGISTRY[key] = MenuAction(
            key=key,
            title=title,
            description=description,
            handler=func,
        )
        return func
    return decorator


# ==============================================================================
# 1. 通用工具与路径解析模块
# ==============================================================================

def clean_cli_path(raw: str) -> str:
    """兼容 macOS Finder 直接拖入终端产生的转义空格与引号"""
    s = raw.strip()
    if not s:
        return ""
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1]
    else:
        try:
            parts = shlex.split(s)
            if len(parts) == 1:
                s = parts[0]
        except ValueError:
            s = s.replace("\\ ", " ")
    return os.path.abspath(os.path.expanduser(s))


def prompt_file_path(prompt_text: str, must_exist: bool = True) -> Optional[str]:
    """交互式获取单个文件路径（支持直接拖入文件，输入 q 返回主菜单）"""
    while True:
        raw = input(f"{prompt_text} (输入 q 返回主菜单): ").strip()
        if raw.lower() == "q":
            return None
        path = clean_cli_path(raw)
        if not path:
            continue
        if must_exist and not os.path.isfile(path):
            print(f"❌ 文件不存在: {path}")
            continue
        return path


def prompt_yes_no(prompt_text: str, default: bool = False) -> bool:
    """交互式 Y/N 确认"""
    hint = "[Y/n]" if default else "[y/N]"
    ans = input(f"{prompt_text} {hint}: ").strip().lower()
    if not ans:
        return default
    return ans in ("y", "yes", "是", "1")


def prompt_multiline_text(prompt_title: str) -> str:
    """读取多行文本输入（用于粘贴多行歌词），在新行输入 END 并回车结束"""
    print(prompt_title)
    print("💡 支持直接粘贴多行歌词；粘贴完成后，请在新的一行输入 END 并回车（直接输入 END 跳过）：")
    lines: List[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip().upper() == "END":
            break
        lines.append(line.strip())
    return "\n".join([ln for ln in lines if ln])


def probe_media_streams(file_path: str) -> dict:
    """使用 ffprobe 完整探测媒体格式与所有轨道元数据"""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        file_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def parse_fps_fraction(video_stream: Optional[dict]) -> Tuple[int, int, str]:
    """解析精确帧率分数 (num, den, expr)"""
    if video_stream:
        for key in ("avg_frame_rate", "r_frame_rate"):
            rate_str = video_stream.get(key, "0/0")
            if "/" in rate_str:
                try:
                    num, den = map(int, rate_str.split("/"))
                    if den > 0 and 1.0 <= (num / den) <= 120.0:
                        return num, den, f"{num}/{den}"
                except ValueError:
                    pass
    return 30, 1, "30/1"


def get_display_dimensions(video_stream: Optional[dict]) -> Tuple[int, int]:
    """探测校正旋转元数据后的真实显示宽高"""
    raw_w = int(video_stream.get("width", 1920)) if video_stream else 1920
    raw_h = int(video_stream.get("height", 1080)) if video_stream else 1080
    rotation = 0
    if video_stream:
        tags = video_stream.get("tags", {})
        if "rotate" in tags:
            try:
                rotation = int(float(tags["rotate"]))
            except ValueError:
                pass
        for sd in video_stream.get("side_data_list", []):
            if "rotation" in sd:
                try:
                    rotation = int(float(sd["rotation"]))
                except ValueError:
                    pass
    if abs(rotation) % 180 == 90:
        return raw_h, raw_w
    return raw_w, raw_h


def format_srt_time(ms: int) -> str:
    ms = max(0, int(round(ms)))
    msec = ms % 1000
    total_sec = ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minute = total_min % 60
    hour = total_min // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d},{msec:03d}"


def parse_srt_time(t_str: str) -> int:
    t_str = t_str.strip().replace(".", ",")
    hms, ms_part = t_str.split(",")
    h, m, s = map(int, hms.split(":"))
    return h * 3600000 + m * 60000 + s * 1000 + int(ms_part)


# ==============================================================================
# 功能 1：视频无损拼接（同编码规格多片段极速合并）
# ==============================================================================

@register_action("1", "视频拼接", "多个相同规格视频无损拼接为一个文件 (concat copy)")
def action_concat_videos() -> None:
    print("\n" + "-" * 55)
    print("🎬 【1. 视频无损拼接】")
    print("💡 支持直接把多个视频文件依次拖入终端（按顺序回车），输入 done 开始拼接，输入 q 取消：")

    video_list: List[str] = []
    while True:
        raw = input(f"  第 {len(video_list) + 1} 个视频路径 (输入 done 开始 / q 取消): ").strip()
        if raw.lower() == "q":
            return
        if raw.lower() == "done":
            if len(video_list) < 2:
                print("⚠️ 至少需要选择 2 个视频文件才能拼接！")
                continue
            break

        try:
            candidates = shlex.split(raw)
        except ValueError:
            candidates = [clean_cli_path(raw)]

        for item in candidates:
            p = clean_cli_path(item)
            if os.path.isfile(p):
                video_list.append(p)
                print(f"    ✓ 已添加 [{len(video_list)}]: {os.path.basename(p)}")
            else:
                print(f"    ❌ 跳过不存在的文件: {p}")

    first_dir = os.path.dirname(video_list[0])
    first_stem, first_ext = os.path.splitext(os.path.basename(video_list[0]))
    default_out = os.path.join(first_dir, f"{first_stem}_merged{first_ext}")

    custom_out = input(f"\n📂 输出文件路径 (直接回车默认: {default_out}): ").strip()
    output_path = clean_cli_path(custom_out) if custom_out else default_out
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="toolbox_concat_") as tmpdir:
        list_txt = os.path.join(tmpdir, "concat_list.txt")
        with open(list_txt, "w", encoding="utf-8") as f:
            for vp in video_list:
                escaped = vp.replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-stats",
            "-f", "concat", "-safe", "0",
            "-i", list_txt,
            "-c", "copy",
            "-movflags", "+faststart",
            output_path,
        ]
        print(f"\n⏳ 正在无损合并 {len(video_list)} 个视频流...")
        try:
            subprocess.run(cmd, check=True)
            print(f"✅ 拼接完成 -> {output_path}")
        except subprocess.CalledProcessError as e:
            print(f"❌ 拼接失败（请确认各视频编码/分辨率/帧率完全一致）: {e}")


# ==============================================================================
# 功能 2：音频原格式无损提取（自动检测单轨/多轨交互）
# ==============================================================================

AUDIO_EXT_MAP = {
    "aac": ".m4a",
    "mp3": ".mp3",
    "flac": ".flac",
    "alac": ".m4a",
    "opus": ".opus",
    "vorbis": ".ogg",
    "ac3": ".ac3",
    "eac3": ".eac3",
    "dts": ".dts",
    "pcm_s16le": ".wav",
    "pcm_s24le": ".wav",
    "pcm_s32le": ".wav",
    "pcm_f32le": ".wav",
}


@register_action("2", "音频提取", "无损提取视频中的原始音轨（单轨直出，多轨可选）")
def action_extract_audio() -> None:
    print("\n" + "-" * 55)
    print("🎧 【2. 音频无损提取】")
    video_path = prompt_file_path("👉 请拖入或输入视频文件路径")
    if not video_path:
        return

    try:
        info = probe_media_streams(video_path)
    except Exception as e:
        print(f"❌ 探测媒体轨道失败: {e}")
        return

    audio_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not audio_streams:
        print("⚠️ 该视频文件不包含任何音频轨道！")
        return

    selected_idx = 0
    if len(audio_streams) == 1:
        s = audio_streams[0]
        print(
            f"ℹ️  检测到唯一音轨: 编码={s.get('codec_name', 'unknown')} | "
            f"采样率={s.get('sample_rate', '?')}Hz | 声道={s.get('channels', '?')}ch，直接提取..."
        )
    else:
        print(f"\n📋 检测到 {len(audio_streams)} 条音频轨道，请选择要提取的轨道：")
        for idx, s in enumerate(audio_streams):
            tags = s.get("tags", {})
            lang = tags.get("language", "und")
            title = tags.get("title", "")
            kbps = int(int(s.get("bit_rate", 0)) / 1000) if s.get("bit_rate") else 0
            br_str = f"{kbps}kbps" if kbps > 0 else "未知码率"
            print(
                f"  [{idx}] Stream #{s.get('index')} | 编码: {s.get('codec_name')} | "
                f"语言: {lang} | {s.get('sample_rate')}Hz {s.get('channels')}ch | {br_str} {title}"
            )
        while True:
            choice = input(f"👉 请输入音轨编号 [0-{len(audio_streams) - 1}] (默认 0): ").strip()
            if choice == "":
                selected_idx = 0
                break
            if choice.isdigit() and 0 <= int(choice) < len(audio_streams):
                selected_idx = int(choice)
                break
            print("⚠️ 输入无效，请重新输入。")

    target_stream = audio_streams[selected_idx]
    codec_name = target_stream.get("codec_name", "aac").lower()
    ext = AUDIO_EXT_MAP.get(codec_name, ".mka")

    base_dir = os.path.dirname(video_path)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    suffix = f"_track{selected_idx}" if len(audio_streams) > 1 else ""
    output_path = os.path.join(base_dir, f"{stem}{suffix}{ext}")

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-stats",
        "-i", video_path,
        "-map", f"0:a:{selected_idx}",
        "-c:a", "copy",
        output_path,
    ]
    try:
        subprocess.run(cmd, check=True)
        print(f"✅ 音频提取完成 -> {output_path}")
    except subprocess.CalledProcessError as e:
        print(f"❌ 音频提取失败: {e}")


# ==============================================================================
# 功能 3：本地 SenseVoiceSmall 字幕生成（口播 + 吉他弹唱双模式 + 大模型精修 + SRT & FCPXML）
# ==============================================================================

_ASR_MODEL_CACHE = None
_VAD_MODEL_CACHE: Dict[int, object] = {}
SENSEVOICE_TAG_PATTERN = re.compile(r"<\|[^|]+\|>")
PUNCT_PATTERN = re.compile(r"^[\s\W_]+|[\s\W_]+$", re.UNICODE)


def get_local_models(max_end_silence_ms: int = 500):
    """单例缓存加载 fsmn-vad 与 SenseVoiceSmall（按口播/弹唱模式区分 VAD 尾音闭合阈值）"""
    global _ASR_MODEL_CACHE, _VAD_MODEL_CACHE
    from funasr import AutoModel

    if max_end_silence_ms not in _VAD_MODEL_CACHE:
        print(f"⏳ 正在加载本地语音端点检测模型 (fsmn-vad, 尾音闭合={max_end_silence_ms}ms)...")
        _VAD_MODEL_CACHE[max_end_silence_ms] = AutoModel(
            model="fsmn-vad",
            trust_remote_code=False,
            device="cpu",
            max_single_segment_time=18000 if max_end_silence_ms > 500 else 15000,
            max_end_silence_time=max_end_silence_ms,
            disable_update=True,
            disable_pbar=True,
            disable_log=True,
        )
    if _ASR_MODEL_CACHE is None:
        print("⏳ 正在加载本地语音识别模型 (iic/SenseVoiceSmall)...")
        _ASR_MODEL_CACHE = AutoModel(
            model="iic/SenseVoiceSmall",
            trust_remote_code=False,
            device="cpu",
            disable_update=True,
            disable_pbar=True,
            disable_log=True,
        )
    return _VAD_MODEL_CACHE[max_end_silence_ms], _ASR_MODEL_CACHE


def clean_asr_token(text: str) -> str:
    no_tags = SENSEVOICE_TAG_PATTERN.sub("", text).replace("\u2581", " ")
    return PUNCT_PATTERN.sub("", no_tags).strip()


def apply_custom_glossary(text: str, glossary: List[str]) -> str:
    """结合用户输入的特殊词汇表做智能大小写规范化与同音纠偏修正"""
    result = text
    for term in glossary:
        term = term.strip()
        if not term:
            continue
        if "=" in term:
            wrong, right = term.split("=", 1)
            wrong, right = wrong.strip(), right.strip()
            if wrong and right:
                result = re.sub(re.escape(wrong), right, result, flags=re.IGNORECASE)
        else:
            if re.search(r"[A-Za-z]", term):
                result = re.sub(re.escape(term), term, result, flags=re.IGNORECASE)
    return result


def compute_10ms_rms(samples: np.ndarray, sample_rate: int = 16000) -> Tuple[np.ndarray, float]:
    """计算 10ms 帧 RMS 能量包络，用于弹唱起音与长拖音尾音边界吸附"""
    frame_len = int(sample_rate * 0.01)
    num_frames = len(samples) // frame_len
    if num_frames == 0:
        return np.array([], dtype=np.float32), 0.003
    frames = samples[: num_frames * frame_len].reshape(num_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    if len(rms) >= 3:
        rms = np.convolve(rms, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    noise_floor = min(float(np.percentile(rms, 12)), 0.015)
    return rms, noise_floor


def refine_song_chunk_boundaries(
    chunks_ms: List[Tuple[int, int]],
    rms: np.ndarray,
    noise_floor: float,
    total_ms: int,
) -> List[Tuple[int, int]]:
    """
    吉他弹唱/演唱模式专项境界优化：
    1. 句首起唱同步：向左回溯寻找人声起振沿，避免气声弱起吞字或抢拍
    2. 句尾拖腔保留：向右追踪尾音渐弱包络，避免长拖音被提前切断
    """
    num_frames = len(rms)
    if num_frames == 0 or not chunks_ms:
        return chunks_ms

    onset_thresh = max(noise_floor * 1.9, 0.0055)
    tail_thresh = max(noise_floor * 1.45, 0.0035)

    refined: List[Tuple[int, int]] = []
    for idx, (s_ms, e_ms) in enumerate(chunks_ms):
        prev_limit_ms = refined[-1][1] if refined else 0
        next_limit_ms = chunks_ms[idx + 1][0] if idx + 1 < len(chunks_ms) else total_ms

        # 1. 句首回溯（最多向前探测 250ms 找到起唱能量点）
        s_f = max(prev_limit_ms // 10, max(0, (s_ms - 250) // 10))
        e_search_f = min(num_frames - 1, (s_ms + 120) // 10)
        new_s_ms = s_ms
        for f in range(s_f, e_search_f + 1):
            if rms[f] >= onset_thresh:
                new_s_ms = max(prev_limit_ms, f * 10 - 30)
                break

        # 2. 句尾延伸（最多向后追踪 900ms 覆盖长拖音衰减）
        cur_end_f = min(num_frames - 1, e_ms // 10)
        max_tail_f = min(num_frames - 1, min(next_limit_ms, e_ms + 900) // 10)
        new_e_ms = e_ms
        quiet_run = 0
        for f in range(cur_end_f, max_tail_f + 1):
            if rms[f] >= tail_thresh:
                quiet_run = 0
                new_e_ms = min(next_limit_ms, (f + 1) * 10 + 80)
            else:
                quiet_run += 1
                if quiet_run >= 15:  # 连续 150ms 低于尾音阈值则收尾
                    break

        refined.append((new_s_ms, max(new_s_ms + 120, new_e_ms)))
    return refined


def extract_timed_tokens(
    media_path: str,
    glossary: List[str],
    is_song_mode: bool = False,
    vocal_filter: bool = False,
) -> List[dict]:
    """提取音频 -> (木吉他弹唱人声增强滤波) -> fsmn-vad 分段 -> SenseVoiceSmall 识别"""
    import wave

    if HAS_JIEBA:
        for term in glossary:
            word = term.split("=", 1)[-1].strip()
            if word:
                jieba.add_word(word)

    vad_silence_ms = 900 if is_song_mode else 500
    vad_model, asr_model = get_local_models(max_end_silence_ms=vad_silence_ms)

    with tempfile.TemporaryDirectory(prefix="toolbox_asr_") as tmpdir:
        wav_path = os.path.join(tmpdir, "audio_16k.wav")

        # 木吉他弹唱专项声学滤波：
        # 1. highpass=f=185: 切除木吉他箱体低频共鸣与低音弦嗡鸣
        # 2. lowpass=f=5800: 滤除钢弦拨弦/指甲摩擦高频杂音
        # 3. equalizer=f=2200: 提升人声咬字清晰度频段 (+3.5dB)
        # 4. acompressor: 压平扫弦动态峰值，托起轻声唱腔
        af_args = []
        if is_song_mode and vocal_filter:
            af_args = [
                "-af",
                "pan=mono|c0=0.5*c0+0.5*c1,"
                "highpass=f=185,lowpass=f=5800,"
                "equalizer=f=2200:t=q:w=1.2:g=3.5,"
                "acompressor=threshold=-22dB:ratio=2.8:attack=8:release=120",
            ]
            print("🎸 已启用木吉他弹唱人声增强滤波（切箱鸣 + 提人声咬字）...")

        subprocess.run(
            [
                "ffmpeg", "-y", "-threads", "1", "-loglevel", "error",
                "-i", media_path,
                "-vn", "-fflags", "+bitexact",
                *af_args,
                "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                wav_path,
            ],
            check=True,
        )

        with wave.open(wav_path, "rb") as wf:
            sr = wf.getframerate()
            samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

        total_ms = round(len(samples) / sr * 1000)
        rms, noise_floor = compute_10ms_rms(samples, sample_rate=sr)

        vad_res = vad_model.generate(input=wav_path)
        raw_segs = vad_res[0].get("value", []) if vad_res else []

        pad_before = 180 if is_song_mode else 80
        pad_after = 450 if is_song_mode else 220

        chunks_ms: List[Tuple[int, int]] = []
        for seg in raw_segs:
            if isinstance(seg, (list, tuple)) and len(seg) >= 2:
                s_ms = max(0, round(float(seg[0])) - pad_before)
                e_ms = min(total_ms, round(float(seg[1])) + pad_after)
                if chunks_ms and s_ms < chunks_ms[-1][1]:
                    mid = (chunks_ms[-1][1] + s_ms) // 2
                    chunks_ms[-1] = (chunks_ms[-1][0], mid)
                    s_ms = mid
                if e_ms > s_ms + 100:
                    chunks_ms.append((s_ms, e_ms))

        if not chunks_ms:
            chunks_ms = [(0, total_ms)]

        if is_song_mode:
            chunks_ms = refine_song_chunk_boundaries(chunks_ms, rms, noise_floor, total_ms)

        mode_label = "吉他弹唱/演唱模式" if is_song_mode else "口播模式"
        print(f"🎙️ 正在识别语音内容（{mode_label} | 共 {len(chunks_ms)} 个乐句/语段）...")
        raw_tokens: List[dict] = []

        for c_start, c_end in chunks_ms:
            chunk_audio = samples[int(c_start * sr / 1000) : int(c_end * sr / 1000)]
            if len(chunk_audio) < int(sr * 0.1):
                continue

            res = asr_model.generate(
                input=chunk_audio,
                cache={},
                language="auto",
                use_itn=True,
                output_timestamp=True,
            )
            if not res:
                continue

            item = res[0]
            raw_text = item.get("text", "")
            # 过滤纯吉他前奏/间奏中无真实人声事件的误触发片段
            if is_song_mode and "<|nospeech|>" in raw_text.lower():
                continue

            words_list = item.get("words")
            ts_list = item.get("timestamp")

            chunk_tokens: List[dict] = []
            if isinstance(words_list, list) and isinstance(ts_list, list) and len(words_list) == len(ts_list):
                for raw_w, ts_pair in zip(words_list, ts_list):
                    if not isinstance(raw_w, str) or SENSEVOICE_TAG_PATTERN.fullmatch(raw_w.strip()):
                        continue
                    cleaned = clean_asr_token(raw_w)
                    if not cleaned:
                        continue
                    ws = max(c_start, min(c_end - 10, c_start + round(float(ts_pair[0]))))
                    we = max(ws + 10, min(c_end, c_start + round(float(ts_pair[1]))))
                    chunk_tokens.append({"word": cleaned, "start": ws, "end": we})
            else:
                clean_txt = clean_asr_token(raw_text)
                pieces = re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", clean_txt)
                if pieces:
                    dur = max(10 * len(pieces), c_end - c_start)
                    cur = c_start
                    for p in pieces:
                        w_dur = max(10, round(dur * len(p) / max(1, len(clean_txt))))
                        chunk_tokens.append({"word": p, "start": cur, "end": min(c_end, cur + w_dur)})
                        cur += w_dur

            # 弹唱模式专项：句首吸附起唱瞬间，句尾延伸覆盖长拖音衰减
            if is_song_mode and chunk_tokens:
                if chunk_tokens[0]["start"] - c_start <= 350:
                    chunk_tokens[0]["start"] = c_start
                if c_end - chunk_tokens[-1]["end"] <= 1200:
                    chunk_tokens[-1]["end"] = c_end

            raw_tokens.extend(chunk_tokens)

        gc.collect()

    merged_tokens: List[dict] = []
    for tok in raw_tokens:
        if not merged_tokens:
            merged_tokens.append({"id": 0, "word": tok["word"], "start": tok["start"], "end": tok["end"]})
            continue
        prev = merged_tokens[-1]
        gap = tok["start"] - prev["end"]
        both_ascii = bool(re.fullmatch(r"[A-Za-z0-9]+", prev["word"])) and bool(re.fullmatch(r"[A-Za-z0-9]+", tok["word"]))
        if both_ascii and gap < 60 and len(prev["word"] + tok["word"]) <= 16:
            prev["word"] += tok["word"]
            prev["end"] = max(prev["end"], tok["end"])
        else:
            merged_tokens.append({
                "id": len(merged_tokens),
                "word": tok["word"],
                "start": tok["start"],
                "end": tok["end"],
            })

    return merged_tokens


def smooth_caption_timings(captions: List[dict], is_song_mode: bool = False) -> List[dict]:
    """平滑相邻字幕衔接间隙；弹唱模式下额外保留句尾拖音驻留时间"""
    tail_hold_ms = 550 if is_song_mode else 120
    final_hold_ms = 800 if is_song_mode else 200
    merge_gap_ms = 120 if is_song_mode else 180

    for i in range(len(captions)):
        if i + 1 < len(captions):
            nxt_s = captions[i + 1]["start"]
            gap = nxt_s - captions[i]["end"]
            if gap < 0:
                captions[i]["end"] = nxt_s
            elif gap < merge_gap_ms:
                captions[i]["end"] = nxt_s
            else:
                safe_limit = max(captions[i]["end"], nxt_s - (80 if is_song_mode else 0))
                captions[i]["end"] = min(safe_limit, captions[i]["end"] + tail_hold_ms)
        else:
            captions[i]["end"] += final_hold_ms
    return captions


def group_tokens_by_rules(
    tokens: List[dict],
    glossary: List[str],
    max_visual_chars: float = 17.5,
    is_song_mode: bool = False,
) -> List[dict]:
    """本地规则断句：弹唱模式下按 450ms 乐句气口断行，口播模式下按 300ms 停顿断行"""
    if not tokens:
        return []

    pause_break_ms = 450 if is_song_mode else 300

    def join_and_measure(words: List[str]) -> Tuple[float, str]:
        s = ""
        for w in words:
            if s and re.fullmatch(r"[A-Za-z0-9._-]+", s[-1]) and re.fullmatch(r"[A-Za-z0-9._-]+", w[0]):
                s += " " + w
            else:
                s += w
        vlen = sum(1.0 if "\u4e00" <= c <= "\u9fff" else 0.55 for c in s)
        return vlen, s

    captions: List[dict] = []
    cur_words = [tokens[0]["word"]]
    cur_s = tokens[0]["start"]
    cur_e = tokens[0]["end"]

    for tok in tokens[1:]:
        gap = tok["start"] - cur_e
        vlen, _ = join_and_measure(cur_words + [tok["word"]])
        if gap >= pause_break_ms or vlen > max_visual_chars:
            _, line_txt = join_and_measure(cur_words)
            captions.append({
                "start": cur_s,
                "end": cur_e,
                "text": apply_custom_glossary(line_txt, glossary),
            })
            cur_words = [tok["word"]]
            cur_s = tok["start"]
            cur_e = tok["end"]
        else:
            cur_words.append(tok["word"])
            cur_e = max(cur_e, tok["end"])

    if cur_words:
        _, line_txt = join_and_measure(cur_words)
        captions.append({
            "start": cur_s,
            "end": cur_e,
            "text": apply_custom_glossary(line_txt, glossary),
        })

    return smooth_caption_timings(captions, is_song_mode=is_song_mode)


def parse_llm_json_safe(raw_text: str) -> dict:
    """兼容推理模型思考标签与 Markdown 代码块的稳健 JSON 解析（空/无 JSON 时给出可诊断错误）"""
    raw = raw_text or ""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s == -1 or e <= s:
            # 回退：部分模型把 JSON 直接吐在思考区里；思考区可能含杂乱大括号，
            # 故从最后一个 "{" 向前逐个尝试，取首个能完整解析的对象（答案通常在末尾）
            re_ = raw.rfind("}")
            parsed_obj = None
            pos = raw.rfind("{")
            while pos != -1 and re_ > pos:
                try:
                    parsed_obj = json.loads(raw[pos:re_ + 1])
                    break
                except json.JSONDecodeError:
                    pos = raw.rfind("{", 0, pos)
            if parsed_obj is not None:
                return parsed_obj
            preview = cleaned[:120].replace("\n", "\\n")
            raise ValueError(f"响应中未找到 JSON 对象（前120字符: {preview!r}）")
        else:
            cleaned = cleaned[s:e + 1]
    return json.loads(cleaned)


def refine_captions_with_llm(
    tokens: List[dict],
    glossary: List[str],
    max_visual_chars: float,
    api_key: str,
    base_url: str,
    model_name: str,
    is_song_mode: bool = False,
    reference_lyrics: str = "",
) -> Optional[List[dict]]:
    """
    混合架构核心：
    - 大模型只负责：1) 结合上下文/参考歌词修正同音错别字；2) 按语义/歌词意群划分 [start_id, end_id]
    - Python 本地回填：严格使用 tokens[start_id]['start'] 与 tokens[end_id]['end']，保证音画同步
    """
    if not tokens:
        return []

    # ---- 思考控制配置（分批策略依赖它，故须前置计算）----
    # LLM_THINKING: 不设=自动（智谱端点尝试 thinking:disabled）；low/medium/high/minimal=发 reasoning_effort；
    #               off=对任意端点强制尝试关闭 thinking。端点拒绝参数会自动记住并不再发送。
    # LLM_BATCH_TOKENS=数字 可覆盖分批词元上限；LLM_MAX_TOKENS 覆盖 token 预算基准（默认 8192）。
    max_tokens_budget = int(os.getenv("LLM_MAX_TOKENS", "8192"))
    thinking_mode = os.getenv("LLM_THINKING", "").strip().lower()
    extra_body: dict = {}
    thinking_endpoint = False
    if thinking_mode in ("low", "medium", "high", "minimal"):
        extra_body = {"reasoning_effort": thinking_mode}
        thinking_endpoint = True
    elif thinking_mode in ("off", "disable", "disabled", "0", "false"):
        extra_body = {"thinking": {"type": "disabled"}}
        thinking_endpoint = True
    elif "bigmodel.cn" in base_url or "zhipu" in base_url.lower():
        # 智谱端点默认深度思考，字幕对齐是机械任务：优先尝试关闭；被 400 拒绝则记住不再发
        extra_body = {"thinking": {"type": "disabled"}}
        thinking_endpoint = True

    # 分批大小：思考型端点用小批量——单批任务越小，无谓推理越短、失败重试代价越低
    env_batch = os.getenv("LLM_BATCH_TOKENS", "").strip()
    if env_batch.isdigit() and int(env_batch) >= 60:
        batch_token_limit = int(env_batch)
    elif thinking_endpoint:
        batch_token_limit = 700
    else:
        batch_token_limit = 2000 if (is_song_mode and reference_lyrics) else 1500
    split_gap_ms = 1200 if is_song_mode else 600

    batches: List[List[dict]] = []
    cur_batch = [tokens[0]]
    for tok in tokens[1:]:
        gap = tok["start"] - cur_batch[-1]["end"]
        if (gap >= split_gap_ms and len(cur_batch) >= 35) or len(cur_batch) >= batch_token_limit:
            batches.append(cur_batch)
            cur_batch = [tok]
        else:
            cur_batch.append(tok)
    if cur_batch:
        batches.append(cur_batch)

    char_limit = int(max_visual_chars)
    glossary_note = f"用户指定的专有名词/替换参考：{', '.join(glossary)}。" if glossary else ""

    if is_song_mode:
        lyrics_section = (
            f"\n【用户提供的标准参考歌词】\n{reference_lyrics}\n"
            "请务必以标准参考歌词的用字和分行结构为准，将识别出的词元与对应歌词行对齐替换（修复因吉他伴奏或唱腔导致的同音错字/漏字/多字）。\n"
            if reference_lyrics
            else ""
        )
        system_prompt = (
            "你是一名专业的音乐 MV 歌词校对与时间轴对齐编辑。你会收到一段带唯一整数 `id` 的歌曲演唱识别词元列表。\n"
            "请完成以下任务：\n"
            "1. **按乐句韵律断句**：将同一句歌词的词元合并为一行字幕，优先依据 `gap_before_ms` 乐句停顿与歌词韵律自然断行，"
            f"单行尽量控制在 {char_limit} 个汉字以内（超长乐句可在语义气口处拆分为两行），不要加句末句号或逗号。\n"
            "2. **歌词纠偏**：修正伴奏干扰导致的谐音错别字、英文大小写及中英文空格。\n"
            f"{glossary_note}{lyrics_section}"
            "【严格约束】\n"
            "- 每个字幕条目的 `start_id` 和 `end_id` 必须严格对应输入词元的真实 `id`（`start_id` 对应本句第一个唱出的字，`end_id` 对应本句最后一个拖音结束的字），覆盖全部词元且不重不漏。\n"
            "- 只输出合法 JSON 对象，格式如下：\n"
            '{"captions": [{"start_id": 0, "end_id": 6, "text": "校对后的单句歌词"}]}'
        )
    else:
        system_prompt = (
            "你是一名专业的短视频字幕校对与语义断句编辑。你会收到一段带唯一整数 `id` 的语音识别词元列表。\n"
            "请完成两项任务：\n"
            "1. **语义意群断句**：将连续的词元合并为适合屏幕展示的短句，每行中文尽量控制在 "
            f"{char_limit} 个汉字以内（英文单词按半个汉字宽度估算），严禁在完整词组中间硬劈断句。\n"
            "2. **同音错别字纠偏**：结合上下文语境修正语音识别产生的同音错字、英文大小写及中英文空格"
            "（去除句末无意义的逗号/句号，保留问号或感叹号以体现语气）。\n"
            f"{glossary_note}\n"
            "【严格约束】\n"
            "- 每个字幕条目的 `start_id` 和 `end_id` 必须严格对应输入词元的真实 `id`，覆盖全部词元且不重不漏。\n"
            "- 只输出合法 JSON 对象，格式如下：\n"
            '{"captions": [{"start_id": 0, "end_id": 6, "text": "纠错断句后的字幕文本"}]}'
        )

    client = OpenAI(api_key=api_key, base_url=base_url)
    token_map = {t["id"]: t for t in tokens}
    refined_captions: List[dict] = []


    task_desc = "歌词对齐与纠偏" if is_song_mode else "语义断句与错字纠偏"
    print(f"🤖 正在调用大模型 ({model_name}) 进行{task_desc}（共 {len(batches)} 批）...")

    batch_ok = 0
    for b_idx, batch in enumerate(batches, 1):
        payload = {
            "tokens": [
                {
                    "id": t["id"],
                    "word": t["word"],
                    "gap_before_ms": max(0, t["start"] - token_map[t["id"] - 1]["end"]) if t["id"] > 0 else 0,
                }
                for t in batch
            ]
        }
        user_msg = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if thinking_endpoint:
            # 思考型端点：请求里提示模型直接输出，压短无谓推理长度
            user_msg += "\n（请直接输出结果 JSON，不要进行冗长推理）"

        batch_failed = False
        try:
            # 预算阶梯：思考型模型的推理 token 计入 max_tokens，正文为空时逐级抬高（实测思考可达数万字）
            ladder: List[int] = []
            for b in (max_tokens_budget, max(max_tokens_budget, 32768), 65536):
                if not ladder or b > ladder[-1]:
                    ladder.append(b)
            parsed = None
            for attempt_i, budget in enumerate(ladder):
                kwargs = dict(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    max_tokens=budget,
                )
                if extra_body:
                    kwargs["extra_body"] = dict(extra_body)
                try:
                    resp = client.chat.completions.create(**kwargs)
                except BadRequestError:
                    if kwargs.get("extra_body"):
                        # 端点拒绝 thinking 参数：本会话剩余请求不再携带，同一预算立即重发
                        print("   ⚠️ 端点不接受思考开关参数，后续请求不再携带")
                        extra_body = {}
                        kwargs.pop("extra_body", None)
                        try:
                            resp = client.chat.completions.create(**kwargs)
                        except BadRequestError:
                            # thinking 与 response_format 双双被拒：裸合并调用兜底
                            kwargs.pop("response_format", None)
                            kwargs["messages"] = [{"role": "user", "content": f"{system_prompt}\n\n{user_msg}"}]
                            resp = client.chat.completions.create(**kwargs)
                    else:
                        # response_format 不支持：退回裸合并调用
                        kwargs.pop("response_format", None)
                        kwargs["messages"] = [{"role": "user", "content": f"{system_prompt}\n\n{user_msg}"}]
                        resp = client.chat.completions.create(**kwargs)

                msg = resp.choices[0].message
                content = (getattr(msg, "content", None) or "").strip()
                finish = getattr(resp.choices[0], "finish_reason", "") or ""
                if content:
                    parsed = parse_llm_json_safe(content)
                    break
                reasoning_len = len(getattr(msg, "reasoning_content", "") or "")
                if attempt_i + 1 < len(ladder):
                    print(f"   ⚠️ 第 {b_idx} 批正文为空 (finish_reason={finish}, 思考{reasoning_len}字)，"
                          f"token 预算提升至 {ladder[attempt_i + 1]} 重试...")
                else:
                    print(f"   ⚠️ 第 {b_idx} 批正文仍为空 (finish_reason={finish}, 思考{reasoning_len}字)")

            if parsed is None:
                raise ValueError(f"第 {b_idx} 批正文持续为空（思考 token 耗尽全部预算档位，可调高 LLM_MAX_TOKENS）")
            items = parsed.get("captions", [])
            if not items:
                raise ValueError(f"第 {b_idx} 批返回 captions 为空")

            batch_min_id = batch[0]["id"]
            batch_max_id = batch[-1]["id"]

            for cap in items:
                s_id = max(batch_min_id, min(batch_max_id, int(cap["start_id"])))
                e_id = max(s_id, min(batch_max_id, int(cap["end_id"])))
                txt = apply_custom_glossary(str(cap.get("text", "")).strip(), glossary)
                if not txt:
                    continue
                refined_captions.append({
                    "start": token_map[s_id]["start"],
                    "end": token_map[e_id]["end"],
                    "text": txt,
                })
            batch_ok += 1

        except Exception as e:
            # 批次级降级：仅该批回退本地规则断句，已成功批次的结果全部保留
            print(f"   ⚠️ 第 {b_idx} 批精修失败（{e}），该批回退本地规则断句，其余批结果保留")
            local_caps = group_tokens_by_rules(
                batch, glossary=glossary, max_visual_chars=max_visual_chars, is_song_mode=is_song_mode,
            )
            refined_captions.extend(local_caps)
            batch_failed = True

        if len(batches) > 1 and not batch_failed:
            print(f"   ✓ 第 {b_idx}/{len(batches)} 批精修完成")

    if batch_ok == 0:
        print("⚠️ 全部批次均失败，整篇回退本地规则断句")
        return None

    if batch_ok < len(batches):
        print(f"ℹ️ 大模型完成 {batch_ok}/{len(batches)} 批，其余批已用本地规则补齐（时间轴仍由本地回填，同步不受影响）")

    return smooth_caption_timings(refined_captions, is_song_mode=is_song_mode)


def build_srt_text(captions: List[dict]) -> str:
    blocks = []
    for idx, cap in enumerate(captions, 1):
        blocks.append(f"{idx}\n{format_srt_time(cap['start'])} --> {format_srt_time(cap['end'])}\n{cap['text']}\n")
    return "\n".join(blocks)


def parse_srt_text(srt_content: str) -> List[dict]:
    captions: List[dict] = []
    blocks = re.split(r"\n\s*\n", srt_content.strip())
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) >= 3 and "-->" in lines[1]:
            t_parts = lines[1].split("-->")
            try:
                s_ms = parse_srt_time(t_parts[0])
                e_ms = parse_srt_time(t_parts[1])
                text = "\n".join(lines[2:])
                captions.append({"start": s_ms, "end": max(s_ms + 50, e_ms), "text": text})
            except Exception as e:
                print(f"⚠️ 跳过无法解析的字幕块: {lines[1]} ({e})")
    return captions


def ms_to_fcp_rational(ms: int, fps_num: int, fps_den: int) -> str:
    """将毫秒对齐到 Final Cut Pro 帧边界，输出标准有理数时间字符串"""
    frames = max(0, round((ms / 1000.0) * (fps_num / fps_den)))
    total_num = frames * fps_den
    if total_num == 0:
        return "0s"
    g = math.gcd(total_num, fps_num)
    return f"{total_num // g}/{fps_num // g}s"


def build_fcpxml_text(
    captions: List[dict],
    width: int = 1920,
    height: int = 1080,
    fps_num: int = 30,
    fps_den: int = 1,
    project_name: str = "AutoSubtitles",
) -> str:
    """生成 Final Cut Pro 标准 1.10 FCPXML 字幕工程文件"""
    total_ms = captions[-1]["end"] + 1000 if captions else 10000
    total_dur_str = ms_to_fcp_rational(total_ms, fps_num, fps_den)
    frame_dur_str = ms_to_fcp_rational(round(1000.0 * fps_den / fps_num), fps_num, fps_den)

    fcpxml = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(fcpxml, "resources")
    ET.SubElement(
        resources, "format",
        id="r1",
        name=f"FFVideoFormat{width}x{height}p",
        frameDuration=frame_dur_str,
        width=str(width),
        height=str(height),
        colorSpace="1-1-1 (Rec. 709)",
    )
    ET.SubElement(
        resources, "effect",
        id="r2",
        name="Basic Title",
        uid=".../Titles.localized/Bumper:Opener.localized/Basic Title.localized/Basic Title.moti",
    )

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", name=project_name)
    project = ET.SubElement(event, "project", name=project_name)
    sequence = ET.SubElement(
        project, "sequence",
        format="r1",
        duration=total_dur_str,
        tcStart="0s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate="48k",
    )
    spine = ET.SubElement(sequence, "spine")
    gap = ET.SubElement(spine, "gap", name="Gap", offset="0s", duration=total_dur_str)

    font_size = "62" if height > width else "54"
    pos_y = f"-{int(height * 0.36)}" if height > width else f"-{int(height * 0.38)}"

    for idx, cap in enumerate(captions, 1):
        s_ms = cap["start"]
        e_ms = max(s_ms + 100, cap["end"])
        offset_str = ms_to_fcp_rational(s_ms, fps_num, fps_den)
        dur_str = ms_to_fcp_rational(e_ms - s_ms, fps_num, fps_den)

        title = ET.SubElement(
            gap, "title",
            ref="r2",
            lane="1",
            name=f"Caption {idx}",
            offset=offset_str,
            duration=dur_str,
        )
        ET.SubElement(title, "param", name="Position", key="9999/999166631/999166633/1/100/101", value=f"0 {pos_y}")
        ET.SubElement(title, "param", name="Alignment", key="9999/999166631/999166633/2/354/999169573/401", value="1 (Center)")

        text_el = ET.SubElement(title, "text")
        ts_ref = ET.SubElement(text_el, "text-style", ref=f"ts{idx}")
        ts_ref.text = cap["text"]

        ts_def = ET.SubElement(title, "text-style-def", id=f"ts{idx}")
        ET.SubElement(
            ts_def, "text-style",
            font="PingFang SC",
            fontSize=font_size,
            fontFace="Semibold",
            fontColor="1 1 1 1",
            shadowColor="0 0 0 0.85",
            shadowOffset="3 315",
            shadowBlurRadius="4",
            alignment="center",
        )

    raw_xml = ET.tostring(fcpxml, encoding="utf-8")
    pretty_xml = minidom.parseString(raw_xml).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
    lines = pretty_xml.splitlines()
    if lines and lines[0].startswith("<?xml"):
        lines.insert(1, "<!DOCTYPE fcpxml>")
    return "\n".join(lines) + "\n"


@register_action("3", "字幕生成", "SenseVoiceSmall 识别（口播 / 吉他弹唱双模式）-> SRT & FCPXML")
def action_generate_subtitles() -> None:
    print("\n" + "-" * 55)
    print("💬 【3. 本地语音识别与字幕生成 (SRT + FCPXML)】")
    media_path = prompt_file_path("👉 请拖入或输入视频 / 音频文件路径")
    if not media_path:
        return

    # 1. 选择场景模式（口播 vs 吉他弹唱/歌曲演唱）
    print("\n🎯 请选择内容类型：")
    print("  [1] 口播 / 访谈 / 解说（默认，直接回车）")
    print("  [2] 吉他弹唱 / 歌曲演唱（专项优化：起唱同步、句尾长拖音保留、木吉他箱鸣滤波）")
    scene_choice = input("👉 请输入编号 [1-2] (默认 1): ").strip()
    is_song_mode = (scene_choice == "2")

    vocal_filter = False
    reference_lyrics = ""
    if is_song_mode:
        vocal_filter = prompt_yes_no(
            "🎸 音频中是否包含吉他伴奏（开启木吉他箱鸣切除与人声咬字增强滤波；若已是纯人声干声请选 N）？",
            default=True,
        )
        if prompt_yes_no("📜 手头是否有现成的标准歌词文本（粘贴后可实现几乎零错字精准对齐）？", default=False):
            reference_lyrics = prompt_multiline_text("👉 请粘贴标准歌词文本：")
            if reference_lyrics:
                print(f"   ✓ 已载入参考歌词（共 {len(reference_lyrics.splitlines())} 行）")

    # 2. 探测原视频分辨率与帧率
    width, height, fps_num, fps_den = 1920, 1080, 30, 1
    try:
        info = probe_media_streams(media_path)
        v_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
        if v_streams:
            width, height = get_display_dimensions(v_streams[0])
            fps_num, fps_den, _ = parse_fps_fraction(v_streams[0])
    except Exception:
        pass

    # 3. 用户输入特殊词汇表（可跳过）
    print("\n🔤 请输入特殊词汇 / 专有名词 / 易错词替换（多个词用英文逗号分隔，直接回车跳过）：")
    print("   示例: DeepSeek, Final Cut, M1 Max, DPC=DeepSeek")
    raw_terms = input("👉 特殊词汇: ").strip()
    glossary = [t.strip() for t in re.split(r"[,，]", raw_terms) if t.strip()] if raw_terms else []
    if glossary:
        print(f"   ✓ 已加载 {len(glossary)} 条词汇规则: {glossary}")

    # 4. 询问是否启用大模型进行错别字纠偏与语义/歌词断句（可跳过）
    use_llm = False
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
    model_name = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip()

    if HAS_OPENAI:
        has_valid_key = bool(api_key) and not api_key.startswith("sk-你的")
        llm_purpose = "歌词对齐与错字纠偏" if is_song_mode else "错别字纠偏与语义断句"
        if has_valid_key:
            use_llm = prompt_yes_no(
                f"🤖 检测到已配置大模型 ({model_name})，是否启用 AI {llm_purpose}（锁定原时间轴同步）？",
                default=True,
            )
        else:
            if prompt_yes_no(f"🤖 是否输入 DeepSeek API Key 以启用 {llm_purpose}？", default=bool(reference_lyrics)):
                input_key = input("👉 请输入 DEEPSEEK_API_KEY: ").strip()
                if input_key:
                    api_key = input_key
                    use_llm = True

    # 5. 本地 VAD + SenseVoiceSmall 提取词级时间戳
    tokens = extract_timed_tokens(
        media_path,
        glossary=glossary,
        is_song_mode=is_song_mode,
        vocal_filter=vocal_filter,
    )
    if not tokens:
        print("❌ 未识别到有效语音内容。")
        return

    max_chars = 14.0 if (is_song_mode and height > width) else (12.0 if height > width else 18.5)
    captions: Optional[List[dict]] = None

    if use_llm and api_key:
        captions = refine_captions_with_llm(
            tokens=tokens,
            glossary=glossary,
            max_visual_chars=max_chars,
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            is_song_mode=is_song_mode,
            reference_lyrics=reference_lyrics,
        )

    if captions is None:
        captions = group_tokens_by_rules(
            tokens,
            glossary=glossary,
            max_visual_chars=max_chars,
            is_song_mode=is_song_mode,
        )

    base_dir = os.path.dirname(media_path)
    stem = os.path.splitext(os.path.basename(media_path))[0]
    srt_path = os.path.join(base_dir, f"{stem}.srt")
    fcpxml_path = os.path.join(base_dir, f"{stem}.fcpxml")

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(build_srt_text(captions))

    print(f"\n📝 初版字幕已生成（共 {len(captions)} 条）-> {srt_path}")

    # 6. 生成最终文件前允许手工检查/修改错字及时间轴（可跳过）
    if prompt_yes_no("❓ 生成最终文件前，是否需要暂停并手工检查/修改错字与时间轴？", default=False):
        print("\n" + "=" * 55)
        print("⏸️ 【字幕人工校对模式】已暂停")
        print(f"请打开并编辑以下 SRT 文件（可直接修改文字或时间轴）：\n👉 {srt_path}")
        print("（修改并【保存文件】后，回到此终端按 回车键(Enter) 继续生成最终文件）")
        print("=" * 55)
        input("按下 回车键(Enter) 继续...")

        with open(srt_path, "r", encoding="utf-8") as f:
            edited_srt = f.read()
        parsed = parse_srt_text(edited_srt)
        if parsed:
            captions = parsed
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write(build_srt_text(captions))
            print(f"🔄 已重新加载手工修订后的字幕，共 {len(captions)} 条")
        else:
            print("⚠️ 未能从修改后的文件解析出有效字幕，将沿用初版结果。")

    fcpxml_content = build_fcpxml_text(
        captions,
        width=width,
        height=height,
        fps_num=fps_num,
        fps_den=fps_den,
        project_name=stem,
    )
    with open(fcpxml_path, "w", encoding="utf-8") as f:
        f.write(fcpxml_content)

    print(f"\n🎉 字幕文件生成完毕：")
    print(f"  📄 SRT 字幕文件    : {srt_path}")
    print(f"  🎞️  FCPXML 工程文件 : {fcpxml_path} ({width}x{height} @ {fps_num}/{fps_den}fps)")


# ==============================================================================
# 功能 4：内封字幕轨道提取（自动检测单轨/多轨交互）
# ==============================================================================

SUBTITLE_EXT_MAP = {
    "subrip": ".srt",
    "srt": ".srt",
    "ass": ".ass",
    "ssa": ".ssa",
    "webvtt": ".vtt",
    "mov_text": ".srt",
    "hdmv_pgs_subtitle": ".sup",
    "dvd_subtitle": ".sub",
}


@register_action("4", "字幕提取", "提取视频内封字幕轨道（单轨直出，多轨可选）")
def action_extract_subtitles() -> None:
    print("\n" + "-" * 55)
    print("📑 【5. 视频内封字幕提取】")
    video_path = prompt_file_path("👉 请拖入或输入视频文件路径")
    if not video_path:
        return

    try:
        info = probe_media_streams(video_path)
    except Exception as e:
        print(f"❌ 探测媒体轨道失败: {e}")
        return

    sub_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "subtitle"]
    if not sub_streams:
        print("⚠️ 该视频文件不包含任何内封字幕轨道！（若是画面烧录硬字幕，请使用功能 3 语音识别生成）")
        return

    selected_idx = 0
    if len(sub_streams) == 1:
        s = sub_streams[0]
        lang = s.get("tags", {}).get("language", "und")
        print(f"ℹ️  检测到唯一字幕轨: 格式={s.get('codec_name')} | 语言={lang}，直接提取...")
    else:
        print(f"\n📋 检测到 {len(sub_streams)} 条字幕轨道，请选择要提取的轨道：")
        for idx, s in enumerate(sub_streams):
            tags = s.get("tags", {})
            lang = tags.get("language", "und")
            title = tags.get("title", "")
            print(f"  [{idx}] Stream #{s.get('index')} | 格式: {s.get('codec_name')} | 语言: {lang} | {title}")
        while True:
            choice = input(f"👉 请输入字幕轨编号 [0-{len(sub_streams) - 1}] (默认 0): ").strip()
            if choice == "":
                selected_idx = 0
                break
            if choice.isdigit() and 0 <= int(choice) < len(sub_streams):
                selected_idx = int(choice)
                break
            print("⚠️ 输入无效，请重新输入。")

    target_stream = sub_streams[selected_idx]
    codec_name = target_stream.get("codec_name", "subrip").lower()
    ext = SUBTITLE_EXT_MAP.get(codec_name, ".srt")

    base_dir = os.path.dirname(video_path)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    lang_tag = target_stream.get("tags", {}).get("language", "")
    suffix = f"_{lang_tag}" if lang_tag and lang_tag != "und" else (f"_sub{selected_idx}" if len(sub_streams) > 1 else "")
    output_path = os.path.join(base_dir, f"{stem}{suffix}{ext}")

    codec_args = ["-c:s", "srt"] if codec_name == "mov_text" else ["-c:s", "copy"]

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", video_path,
        "-map", f"0:s:{selected_idx}",
        *codec_args,
        output_path,
    ]
    try:
        subprocess.run(cmd, check=True)
        print(f"✅ 字幕提取完成 -> {output_path}")
    except subprocess.CalledProcessError as e:
        print(f"❌ 字幕提取失败: {e}")


import difflib

# ==============================================================================
# 功能 5：字幕自动同步校正（VAD 密度互相关粗对齐 + ASR 语义检查点精修）
# ==============================================================================

# 线性回归窗口内偏移变化小于该值（毫秒）→ 判定恒定偏移而非帧率漂移
SYNC_DRIFT_TOL_MS = 60.0
# 恒定偏移检查点离散大于该值 → 降低置信度
SYNC_TIGHT_RESIDUAL_MS = 120.0
# 互相关粗对齐搜索窗口（秒）
SYNC_SEARCH_RANGE_S = 120.0


def sync_split_cjk_latin(text: str) -> Tuple[int, int]:
    """统计文本中 CJK 字符数与拉丁字母数，用于字幕语言判定"""
    n_cjk = 0
    n_latin = 0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            n_cjk += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            n_latin += 1
    return n_cjk, n_latin


def sync_is_cjk_subtitle(subs: List[dict]) -> bool:
    """CJK 字符占比 > 30% 视为中文字幕"""
    n_cjk, n_latin = 0, 0
    for s in subs:
        c, l = sync_split_cjk_latin(s["text"])
        n_cjk += c
        n_latin += l
    total = n_cjk + n_latin
    if total == 0:
        return True
    return n_cjk / total > 0.3


def sync_norm_text(text: str, use_latin: bool = False) -> str:
    """匹配用归一化：小写折叠 + 非字母数字（CJK 模式保留汉字）压缩为单空格"""
    s = text.lower()
    if use_latin:
        s = re.sub(r"[^a-z0-9]+", " ", s)
    else:
        s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def read_subtitle_text(path: str) -> Tuple[str, str, str]:
    """级联编码读取字幕文件，返回 (全部文本, 检测到的编码, 换行符)"""
    raw = open(path, "rb").read()
    if raw.startswith(b"\xef\xbb\xbf"):
        encodings = ["utf-8-sig"]
    else:
        encodings = ["utf-8", "gb18030", "big5", "latin-1"]
    chosen = None
    text = None
    for enc in encodings:
        try:
            text = raw.decode(enc)
            chosen = enc
            break
        except (UnicodeDecodeError, LookupError):
            continue
    if text is None:
        raise ValueError("无法识别字幕文件编码")
    newline = "\r\n" if b"\r\n" in raw else "\n"
    return text, chosen, newline


def parse_ass_time(t: str) -> int:
    """解析 ASS 时间 h:mm:ss.cc（厘秒）为毫秒，支持负值"""
    raw = t.strip()
    neg = raw.startswith("-")
    parts = raw.lstrip("-").split(":")
    if len(parts) != 3:
        raise ValueError(f"非法 ASS 时间: {t}")
    h = int(float(parts[0]))
    m = int(float(parts[1]))
    s = float(parts[2])
    ms = h * 3600000 + m * 60000 + round(s * 1000)
    return -ms if neg else ms


def format_ass_time(ms: int) -> str:
    """毫秒转 ASS 时间格式 h:mm:ss.cc（厘秒，截断防止字幕串行越界）"""
    sign = "-" if ms < 0 else ""
    ms = abs(int(ms))
    return f"{sign}{ms // 3600000}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d}.{ms % 1000 // 10:02d}"


ASS_FALLBACK_FIELDS = ["layer", "start", "end", "style", "name",
                       "marginl", "marginr", "marginv", "effect", "text"]


def parse_subtitle_file(path: str) -> Tuple[List[dict], str, str, str]:
    """
    解析 .srt/.ass/.ssa，返回 (条目列表, 格式, 编码, 换行符)。
    条目: {"start", "end", "text"(去标签净文本), "_lines"(SRT 原始行) 或 "_start_raw"/"_end_raw"(ASS 原始时间串)}
    """
    text, enc, newline = read_subtitle_text(path)
    ext = os.path.splitext(path)[1].lower()

    if ext in (".ass", ".ssa"):
        events: List[dict] = []
        fmt_fields: List[str] = []
        in_events = False
        for line in text.splitlines():
            stripped = line.strip()
            low = stripped.lower()
            if low.startswith("[events]"):
                in_events = True
                continue
            if in_events and stripped.startswith("["):
                in_events = False
                continue
            if not in_events:
                continue
            if low.startswith("format:"):
                fmt_fields = [f.strip().lower() for f in stripped.split(":", 1)[1].split(",")]
                continue
            if not low.startswith("dialogue:"):
                continue
            n_fields = len(fmt_fields) if fmt_fields else len(ASS_FALLBACK_FIELDS)
            fields = stripped.split(":", 1)[1].split(",", n_fields - 1)
            if len(fields) < n_fields:
                continue
            names = fmt_fields if fmt_fields else ASS_FALLBACK_FIELDS
            d = dict(zip(names, fields))
            try:
                s_ms = parse_ass_time(d.get("start", ""))
                e_ms = parse_ass_time(d.get("end", ""))
            except ValueError:
                continue
            raw_text = d.get("text", "")
            events.append({
                "start": s_ms,
                "end": max(s_ms + 10, e_ms),
                "text": re.sub(r"\{[^}]*\}", "", raw_text).replace("\\N", " ").replace("\\n", " ").replace("\\h", " "),
                "_start_raw": d.get("start", ""),
                "_end_raw": d.get("end", ""),
            })
        events.sort(key=lambda x: x["start"])
        return events, "ass", enc, newline

    subs = parse_srt_text(text)
    result = [{"start": s["start"], "end": s["end"], "text": s["text"], "_lines": s["text"].split("\n")}
              for s in subs]
    return result, "srt", enc, newline


def write_subtitle_file(src_path: str, out_path: str, entries: List[dict], sub_format: str, enc: str, newline: str) -> None:
    """
    按原格式写回校正后的字幕：ASS 读源文件只替换 Dialogue 时间戳字段（样式/特效原样保留），
    SRT 从条目重建正文。src_path 供 ASS 保留原文使用，其余行逐字复制。
    """
    if sub_format == "ass":
        with open(src_path, "r", encoding=enc, newline="") as f:
            src_text = f.read()
        out_lines: List[str] = []
        in_events = False
        fmt_fields: List[str] = []
        it = iter(entries)
        cur = next(it, None)
        for line in src_text.splitlines():
            stripped = line.strip()
            low = stripped.lower()
            if low.startswith("[events]"):
                in_events = True
                out_lines.append(line)
                continue
            if in_events and low.startswith("format:"):
                fmt_fields = [f_.strip().lower() for f_ in low.split(":", 1)[1].split(",")]
                out_lines.append(line)
                continue
            if in_events and stripped.startswith("["):
                in_events = False
            if in_events and low.startswith("dialogue:") and cur is not None:
                n_fields = len(fmt_fields) if fmt_fields else len(ASS_FALLBACK_FIELDS)
                fields = stripped.split(":", 1)[1].split(",", n_fields - 1)
                si = fmt_fields.index("start") if fmt_fields and "start" in fmt_fields else 1
                ei = fmt_fields.index("end") if fmt_fields and "end" in fmt_fields else 2
                if si < len(fields):
                    fields[si] = cur["_start_raw"]
                if ei < len(fields):
                    fields[ei] = cur["_end_raw"]
                out_lines.append("Dialogue: " + ",".join(fields))
                cur = next(it, None)
                continue
            out_lines.append(line)
        with open(out_path, "w", encoding=enc, newline="") as f:
            f.write(newline.join(out_lines))
            if src_text.endswith("\n") or src_text.endswith("\r"):
                f.write(newline)
    else:
        blocks = []
        for idx, e in enumerate(entries, 1):
            ts = f"{format_srt_time(e['start'])} --> {format_srt_time(e['end'])}"
            blocks.append(f"{idx}{newline}{ts}{newline}{newline.join(e.get('_lines', e['text'].splitlines()))}{newline}")
        with open(out_path, "w", encoding=enc, newline="") as f:
            f.write(newline.join(blocks))


def transform_subtitle_entries(entries: List[dict], a: float, b_ms: float) -> List[dict]:
    """对条目时间轴应用线性变换 t' = a·t + b（毫秒），其余字段原样保留"""
    out = []
    for e in entries:
        s = int(round(a * e["start"] + b_ms))
        ed = max(s + 10, int(round(a * e["end"] + b_ms)))
        out.append({**e, "start": s, "end": ed})
    return out


def _smooth_density(density: np.ndarray) -> np.ndarray:
    """0.5s 均值窗平滑密度曲线，容忍 200ms 级的标注颗粒差"""
    if len(density) >= 5:
        density = np.convolve(density, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    return density


def get_sub_vad_density(media_path: str) -> np.ndarray:
    """
    全片 fsmn-vad 扫描（长片分 10 分钟窗口 + 5s 重叠，8G 内存安全），
    返回语音活动密度曲线（10ms/点，0~1）。
    """
    import wave

    vad_model, _ = get_local_models(max_end_silence_ms=500)

    tmpdir = tempfile.mkdtemp(prefix="toolbox_sync_")
    try:
        wav_path = os.path.join(tmpdir, "audio_16k.wav")
        subprocess.run(
            [
                "ffmpeg", "-y", "-threads", "1", "-loglevel", "error",
                "-i", media_path,
                "-vn", "-fflags", "+bitexact",
                "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                wav_path,
            ],
            check=True,
        )
        with wave.open(wav_path, "rb") as wf:
            sr = wf.getframerate()
            total_frames = wf.getnframes()
            total_ms = round(total_frames / sr * 1000)

            window_ms = 600_000
            hop_ms = 595_000
            activity: List[Tuple[float, float]] = []
            offset_ms = 0
            while offset_ms < total_ms:
                wf.setpos(offset_ms * sr // 1000)
                n_frames = min(total_frames, (min(total_ms, offset_ms + window_ms)) * sr // 1000) - offset_ms * sr // 1000
                seg_i16 = np.frombuffer(wf.readframes(n_frames), dtype=np.int16)
                seg_path = os.path.join(tmpdir, f"seg_{offset_ms}.wav")
                with wave.open(seg_path, "wb") as sf:
                    sf.setnchannels(1)
                    sf.setsampwidth(2)
                    sf.setframerate(sr)
                    sf.writeframes(seg_i16.tobytes())
                vad_res = vad_model.generate(input=seg_path)
                segs = vad_res[0].get("value", []) if vad_res else []
                for sg in segs:
                    if isinstance(sg, (list, tuple)) and len(sg) >= 2:
                        activity.append((offset_ms + float(sg[0]), offset_ms + float(sg[1])))
                offset_ms += hop_ms
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # 重叠窗口区间去重
    activity.sort()
    merged: List[Tuple[float, float]] = []
    for s, e in activity:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    density = np.zeros((total_ms + 9) // 10, dtype=np.float32)
    for s, e in merged:
        i0 = max(0, int(s // 10))
        i1 = min(len(density), int(e // 10) + 1)
        density[i0:i1] = 1.0
    return _smooth_density(density)


def build_sub_density(entries: List[dict], length_ms: int) -> np.ndarray:
    """把字幕条目转成与 VAD 密度同分辨率的说话密度曲线"""
    density = np.zeros((length_ms + 9) // 10, dtype=np.float32)
    for e in entries:
        i0 = max(0, int(e["start"] // 10))
        i1 = min(len(density), int(e["end"] // 10) + 1)
        if i1 > i0:
            density[i0:i1] = 1.0
    return _smooth_density(density)


def sync_cross_correlate(audio_density: np.ndarray, sub_density: np.ndarray) -> Tuple[float, float, float]:
    """
    FFT 互相关扫描（±SYNC_SEARCH_RANGE_S）。
    返回 (最佳偏移毫秒 b, 余弦相似度峰值 [0,1], 峰显著度)。
    约定：b > 0 = 音频语音比同位置字幕晚出现 = 字幕偏快 = 字幕需延后 b。
    """
    n_a = len(audio_density)
    n_s = len(sub_density)
    size = 1
    while size < n_a + n_s:
        size <<= 1

    fa = np.fft.rfft(audio_density, size)
    fb = np.fft.rfft(sub_density, size)
    corr = np.fft.irfft(fa * np.conj(fb), size)

    # 余弦相似度归一化，使峰值具备 [0,1] 可比性
    na = float(np.linalg.norm(audio_density)) or 1.0
    nb = float(np.linalg.norm(sub_density)) or 1.0
    corr = corr / (na * nb)

    max_lag = int(SYNC_SEARCH_RANGE_S * 100)
    # 正滞后 k：音频滞后字幕；负滞后出现在数组尾部 (size - k)
    cand: List[Tuple[int, float]] = []
    head = corr[1 : max_lag + 1]
    k1 = int(np.argmax(head)) + 1
    cand.append((k1, float(head[k1 - 1])))
    if size > 2 * max_lag + 2:
        tail = corr[size - max_lag : size]
        k2 = int(np.argmax(tail)) + size - max_lag
        cand.append((k2 - size, float(tail[k2 - (size - max_lag)])))
    k_best, peak = max(cand, key=lambda x: x[1])

    # 显著度：峰值相对远背景（±15s 环带，剔除 ±2s 近邻）均值之比
    win_bg, win_excl = 1500, 200
    bg_idx = list(range(max(0, k_best - win_bg), max(0, k_best - win_excl))) + \
             list(range(min(size, k_best + win_excl + 1), min(size, k_best + win_bg)))
    bg = corr[bg_idx] if bg_idx else np.zeros(1)
    bg_mean = float(np.mean(np.abs(bg)))
    prominence = float(peak) / bg_mean if bg_mean > 1e-9 else 99.0

    return k_best * 10.0, float(peak), prominence


def pick_checkpoint_lines(entries: List[dict], n: int) -> List[dict]:
    """
    挑 n 条语义检查点：把字幕时间轴均分为 n 槽，每槽选最长且有辨识度的台词，
    保证检查点均匀覆盖全片（帧率漂移拟合依赖长基线分布）。
    """
    usable = [e for e in entries if (e["end"] - e["start"]) >= 800 and len(sync_norm_text(e["text"])) >= 4]
    if len(usable) < n:
        usable = [e for e in entries if len(sync_norm_text(e["text"])) >= 2] or entries
    usable = sorted(usable, key=lambda x: x["start"])
    if not usable:
        return []
    if len(usable) <= n:
        return list(usable)

    t0 = usable[0]["start"]
    t1 = usable[-1]["end"]
    span = (t1 - t0) / n
    picked: List[dict] = []
    used_ids = set()
    for i in range(n):
        lo = t0 + i * span
        hi = t0 + (i + 1) * span
        slot = [e for e in usable if id(e) not in used_ids and e["start"] < hi and e["end"] > lo]
        if not slot:
            continue
        best = max(slot, key=lambda e: (e["end"] - e["start"], len(e["text"])))
        picked.append(best)
        used_ids.add(id(best))
    picked.sort(key=lambda x: x["start"])
    return picked


_MLX_READY = {"announced": False}


def transcribe_checkpoint_audio(
    samples_i16: np.ndarray,
    sr: int,
    use_mlx: bool,
) -> Tuple[str, Optional[str], List[dict]]:
    """
    对检查点音频（int16）转写，返回 (文本, 检测语言或None, 词列表[{w,start_ms,end_ms}] mlx专用)
    """
    with tempfile.TemporaryDirectory(prefix="toolbox_ckpt_") as tmpdir:
        seg_path = os.path.join(tmpdir, "seg.wav")
        with wave.open(seg_path, "wb") as sf:
            sf.setnchannels(1)
            sf.setsampwidth(2)
            sf.setframerate(sr)
            sf.writeframes(samples_i16.tobytes())

        if use_mlx:
            if not _MLX_READY["announced"]:
                model_ref = os.getenv("MLX_WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
                print(f"⏳ 首次调用 mlx-whisper（{model_ref}，首次需加载权重）...")
                _MLX_READY["announced"] = True
            model_ref = os.getenv("MLX_WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
            res = mlx_whisper.transcribe(seg_path, path_or_hf_repo=model_ref, word_timestamps=True)
            segs = res.get("segments", [])
            txt = " ".join(sg.get("text", "") for sg in segs).strip()
            words = []
            for sg in segs:
                for w in sg.get("words", []) or []:
                    wt = str(w.get("word", "")).strip()
                    if wt:
                        words.append({
                            "w": wt,
                            "start_ms": float(w.get("start", 0)) * 1000.0,
                            "end_ms": float(w.get("end", 0)) * 1000.0,
                        })
            return txt, res.get("language"), words
        else:
            _, asr_model = get_local_models(max_end_silence_ms=500)
            res = asr_model.generate(input=seg_path, language="auto", use_itn=True)
            txt = clean_asr_token(res[0].get("text", "")) if res else ""
            return txt, None, []


def _has_hallucination_repeat(hyp: str) -> bool:
    """识别结果的 2~4 字符串连打 ≥3 次视为 Whisper 幻觉"""
    s = hyp.replace(" ", "")
    if len(s) < 6:
        return False
    for L in (2, 3, 4):
        for i in range(0, len(s) - L * 3 + 1):
            if s[i:i + L] * 3 == s[i:i + L * 3]:
                return True
    return False


def sync_asr_checkpoints(
    media_path: str,
    checkpoints: List[dict],
    use_mlx: bool,
) -> List[dict]:
    """
    对每个检查点：wave.seek 截取 [预期±4s] 音频（按需读取，不整片进内存），
    ASR 转写并模糊匹配。返回检查点 + {measured_ms(视频时间轴精确测量, None 失败), confidence, reason}
    匹配成功时优先用 mlx 词级时间戳对齐首个公共词，精度词元级；否则退化为窗口起振沿代理。
    """
    import wave

    tmpdir = tempfile.mkdtemp(prefix="toolbox_sync2_")
    results: List[dict] = []
    try:
        wav_path = os.path.join(tmpdir, "audio_16k.wav")
        subprocess.run(
            [
                "ffmpeg", "-y", "-threads", "1", "-loglevel", "error",
                "-i", media_path,
                "-vn", "-fflags", "+bitexact",
                "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                wav_path,
            ],
            check=True,
        )
        win_ms = 4000
        with wave.open(wav_path, "rb") as wf:
            sr = wf.getframerate()
            total_frames = wf.getnframes()

            for ck in checkpoints:
                exp_ms = ck["expected_ms"]
                s_ms = max(0, exp_ms - win_ms)
                e_ms = min(round(total_frames / sr * 1000), exp_ms + win_ms)
                n_frames = e_ms * sr // 1000 - s_ms * sr // 1000

                def fail(reason: str) -> dict:
                    return {**ck, "measured_ms": None, "confidence": 0.0, "reason": reason}

                if n_frames < sr // 2:
                    results.append(fail("窗口过短"))
                    continue
                wf.setpos(s_ms * sr // 1000)
                seg_i16 = np.frombuffer(wf.readframes(n_frames), dtype=np.int16)
                seg_f = seg_i16.astype(np.float32) / 32768.0

                # 防护1：窗口有效语音占比过低（纯音乐/静音）直接跳过
                rms_here, noise_floor = compute_10ms_rms(seg_f, sr)
                speech_ratio = float(np.mean(rms_here > max(noise_floor * 2.0, 0.004))) if len(rms_here) else 0.0
                if speech_ratio < 0.12:
                    results.append(fail("窗口语音占比过低"))
                    continue

                try:
                    asr_text, lang, words = transcribe_checkpoint_audio(seg_i16, sr, use_mlx)
                except Exception as e:
                    results.append(fail(f"ASR异常: {type(e).__name__}"))
                    continue

                n_cjk, n_latin = sync_split_cjk_latin(ck["text"])
                use_latin = n_latin > n_cjk
                tgt = sync_norm_text(ck["text"], use_latin=use_latin)
                hyp = sync_norm_text(asr_text, use_latin=use_latin)
                ratio = difflib.SequenceMatcher(None, tgt, hyp).ratio() if tgt and hyp else 0.0

                # 防护2：重复 token 连打疑似幻觉
                if _has_hallucination_repeat(hyp) and ratio < 0.5:
                    results.append(fail("识别疑似幻觉"))
                    continue
                if ratio < 0.28:
                    results.append(fail(f"匹配度低({ratio:.2f})"))
                    continue

                measured_ms: Optional[int] = None
                # 词元级精确测量（mlx-whisper 词时间戳 + 双序列公共词对齐）
                if use_mlx and words:
                    tok_tgt = tgt.split()
                    tok_hyp_words = [sync_norm_text(w["w"], use_latin=use_latin) for w in words]
                    tok_hyp_words = [t for t in tok_hyp_words if t]
                    if tok_hyp_words and abs(len(" ".join(tok_hyp_words)) - len(hyp)) <= 2:
                        sm = difflib.SequenceMatcher(None, tok_tgt, tok_hyp_words, autojunk=False)
                        for blk in sm.get_matching_blocks():
                            if blk.size > 0:
                                measured_ms = s_ms + int(round(words[blk.b]["start_ms"]))
                                break
                if measured_ms is None:
                    # 代理：窗口 RMS 包络首个起振沿（0.5s 精度级）
                    rms, nf = compute_10ms_rms(seg_f, sr)
                    thresh = max(nf * 1.5, 0.003)
                    onset = 0
                    for i, v in enumerate(rms):
                        if v >= thresh:
                            onset = i * 10
                            break
                    measured_ms = s_ms + onset

                results.append({**ck, "measured_ms": measured_ms, "confidence": float(ratio), "reason": ""})
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return results


def sync_fit_linear(pairs: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    """
    最小二乘拟合 measured = a·expected + b（毫秒对）。
    返回 (a, 残差标准差, 残差RMS)。a≈1 即恒定偏移。
    """
    n = len(pairs)
    if n < 2:
        if n == 1:
            return 1.0, 0.0, abs(pairs[0][1] - pairs[0][0])
        return 1.0, 0.0, 0.0
    xs = np.array([p[0] for p in pairs], dtype=np.float64)
    ys = np.array([p[1] for p in pairs], dtype=np.float64)
    x_mean = float(np.mean(xs))
    y_mean = float(np.mean(ys))
    sxx = float(np.sum((xs - x_mean) ** 2))
    if sxx < 1e-6:
        return 1.0, 0.0, float(np.sqrt(np.mean((ys - y_mean) ** 2)))
    a = float(np.sum((xs - x_mean) * (ys - y_mean)) / sxx)
    b = y_mean - a * x_mean
    resid = ys - (a * xs + b)
    slope_std = float(np.std(resid)) if n > 2 else 0.0
    resid_rms = float(np.sqrt(np.mean(resid ** 2)))
    return a, slope_std, resid_rms


def analyze_sync_offset(
    media_path: str,
    entries: List[dict],
    checkpoint_n: int = 6,
    manual_offset_ms: Optional[float] = None,
) -> dict:
    """
    主分析（阶段1 粗对齐 + 阶段2 检查点精修）。
    坐标约定：检查点选句基于粗对齐后的字幕（窗口放置用），但拟合配对始终使用
    原始字幕时间 t_sub 与视频实测时间 measured，最终 (a, b) 直接应用于原始字幕。
    返回 {"a", "b_ms", "confidence", "coarse_b", "checkpoints", "use_mlx", "is_drift", "notes"}
    """
    notes: List[str] = []
    is_cjk = sync_is_cjk_subtitle(entries)
    use_mlx = (not is_cjk) and HAS_MLX_WHISPER
    if not is_cjk and not HAS_MLX_WHISPER:
        notes.append("未安装 mlx-whisper，英文台词将回退 SenseVoiceSmall（pip install mlx-whisper 可提升英文精度）")

    # ---- 阶段 1：粗对齐 ----
    if manual_offset_ms is not None:
        coarse_b = float(manual_offset_ms)
        notes.append(f"使用手动偏移 {coarse_b / 1000.0:+.3f}s 跳过互相关扫描")
    else:
        print("🎙️ 正在扫描全片语音活动（fsmn-vad，长片约需 1~2 分钟）...")
        audio_density = get_sub_vad_density(media_path)
        sub_density = build_sub_density(entries, len(audio_density) * 10)
        coarse_b, cos_peak, prominence = sync_cross_correlate(audio_density, sub_density)
        del audio_density, sub_density
        gc.collect()
        notes.append(f"互相关粗对齐: {coarse_b / 1000.0:+.3f}s (相似度{cos_peak:.2f}, 显著度{prominence:.1f})")

    # ---- 阶段 2：语义检查点精修 ----
    shifted = transform_subtitle_entries(entries, 1.0, coarse_b)
    cps = pick_checkpoint_lines(shifted, checkpoint_n)
    if not cps:
        return {"a": 1.0, "b_ms": coarse_b, "confidence": 0.2, "coarse_b": coarse_b,
                "checkpoints": [], "use_mlx": use_mlx, "is_drift": False,
                "notes": notes + ["无可选检查点，仅依赖粗对齐"]}

    # 建立粗对齐后预期能拿到原始字幕时间的映射（检查点按 shifted 选出、窗口按其放置）
    shifted_starts = [c["start"] for c in cps]
    orig_lookup: List[int] = []
    for cs in shifted_starts:
        orig = cs - coarse_b
        # 吸附回原始条目（浮点整除安全）
        nearest = min(entries, key=lambda e: abs(e["start"] - orig))
        orig_lookup.append(nearest["start"])

    engine_label = "mlx-whisper (whisper-large-v3-turbo)" if use_mlx else "SenseVoiceSmall"
    print(f"🎯 共选出 {len(cps)} 个语义检查点（引擎: {engine_label}）...")
    results = sync_asr_checkpoints(
        media_path,
        [{"expected_ms": cs, "orig_ms": od, "text": c["text"]}
         for cs, od, c in zip(shifted_starts, orig_lookup, cps)],
        use_mlx,
    )

    for r in results:
        mark = "✓" if r["measured_ms"] is not None else "✗"
        delta = f"{(r['measured_ms'] - r['expected_ms']) / 1000.0:+.3f}s" if r["measured_ms"] is not None else r["reason"]
        print(f"   {mark} 检查点 @ {format_srt_time(r['orig_ms'])}  {delta}")

    matched = [r for r in results if r["measured_ms"] is not None]
    notes.append(f"检查点匹配: {len(matched)}/{len(results)}")

    def finalize(a_fit: float, b_fit: float, conf: float, drift: bool) -> dict:
        return {"a": a_fit, "b_ms": b_fit, "confidence": conf, "coarse_b": coarse_b,
                "checkpoints": results, "use_mlx": use_mlx, "is_drift": drift, "notes": notes}

    # 在【原始字幕时间】坐标系拟合：measured ≈ a·t_sub + b
    if len(matched) < 2:
        if len(matched) == 1:
            off = matched[0]["measured_ms"] - matched[0]["orig_ms"]
            notes.append(f"仅 1 个检查点匹配，采用其偏移 {off / 1000.0:+.3f}s，置信度受限")
            return finalize(1.0, float(off), 0.35, False)
        notes.append("检查点全部未匹配，仅依赖粗对齐")
        return finalize(1.0, coarse_b, 0.15, False)

    pts = [(float(r["orig_ms"]), float(r["measured_ms"])) for r in matched]
    a, slope_std, resid_rms = sync_fit_linear(pts)

    # 漂移判定：a≠1 在字幕时间轴末端造成的位移是否超阈值（相对时间轴长度归一）
    t_extent = max(p[0] for p in pts) - min(p[0] for p in pts)
    drift_ms = abs(a - 1.0) * max(abs(p[0]) for p in pts)
    is_drift = drift_ms > SYNC_DRIFT_TOL_MS and resid_rms < max(500.0, t_extent * 0.01)

    match_rate = len(matched) / len(results)
    if is_drift:
        conf = 0.4 + 0.4 * match_rate - min(0.2, resid_rms / 2000.0)
        notes.append(f"检测到帧率漂移: 缩放 a={a:.6f}（末端位移≈{drift_ms:.0f}ms, 残差{resid_rms:.0f}ms）")
    else:
        a = 1.0
        offs = [y - x for x, y in pts]
        b_fit = float(np.mean(offs))
        spread = float(np.std(offs))
        notes.append(f"恒定偏移: {b_fit / 1000.0:+.3f}s (检查点离散±{spread:.0f}ms)")
        conf = 0.5 + 0.4 * match_rate - min(0.3, resid_rms / 1500.0)
        if spread > SYNC_TIGHT_RESIDUAL_MS:
            conf -= 0.15
    if len(matched) >= 5:
        conf = min(1.0, conf + 0.05)
    conf = max(0.05, min(1.0, conf))

    if is_drift:
        b_fit = float(np.mean([y - a * x for x, y in pts]))
        return finalize(a, b_fit, conf, True)
    return finalize(a, float(np.mean([y - x for x, y in pts])), conf, False)


def format_offset_direction(b_ms: float) -> str:
    """人类可读的偏移方向说明"""
    if abs(b_ms) < 50:
        return "基本同步"
    if b_ms > 0:
        return f"字幕需延后 {b_ms / 1000.0:.3f}s（字幕偏快）"
    return f"字幕需提前 {-b_ms / 1000.0:.3f}s（字幕偏慢）"


# ------------------------------------------------------------------ #
# 模式 2：参考字幕对齐（用一份已同步字幕的时间戳修正另一份，无需视频）
# ------------------------------------------------------------------ #

def sync_extract_latin_tokens(text: str) -> List[str]:
    """提取拉丁词元（两侧统一清洗：标签/注释/符号/CJK 全部剔除，保证可比）"""
    t = re.sub(r"\{[^}]*\}", "", text)
    t = t.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")
    t = re.sub(r"\[[^\]]*\]", " ", t)
    t = re.sub(r"\([^)]*\)", " ", t)
    t = re.sub(r"[♪♫]", " ", t)
    t = re.sub(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]", " ", t)
    toks = []
    for w in re.findall(r"[a-z0-9']+", t.lower()):
        w = w.strip("'")
        if w:
            toks.append(w)
    return toks


def sync_extract_cjk_tokens(text: str) -> List[str]:
    """提取中文词元（有 jieba 用分词，否则单字兜底）"""
    t = re.sub(r"\{[^}]*\}", "", text)
    t = t.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")
    t = re.sub(r"[\[【][^\]】]*[\]】]", " ", t)
    if HAS_JIEBA:
        return [w for w in jieba.lcut(t) if re.search(r"[\u4e00-\u9fff]", w)]
    return re.findall(r"[\u4e00-\u9fff]", t)


def sync_cue_tokens(text: str, channel: str) -> List[str]:
    """按通道提取比对词元：cjk=中文，latin=英文/西文"""
    if channel == "cjk":
        return sync_extract_cjk_tokens(text)
    return sync_extract_latin_tokens(text)


def sync_align_times_to_reference(ref_entries: List[dict], tgt_entries: List[dict]) -> Optional[dict]:
    """
    参考字幕对齐核心管线：
    1. 以参考字幕主导语言选定词元通道（中英双语目标字幕自动只取英文行）
    2. 全片词元流 SequenceMatcher 全局对齐（autojunk=False），目标词 → 参考词索引映射
    3. 逐目标 cue 反查参考 cue 区间与 cue 内词偏移，分数插值重建精确时间
    4. 未映射 cue 用「原时间→新时间」线性模型兜底
    5. 防重叠收口（相邻中点劈开，≥1ms 间隙）
    返回 None 表示无法建立映射（无共同词元/文本）。
    """
    notes: List[str] = []
    is_cjk_ref = sync_is_cjk_subtitle(ref_entries)
    channel = "cjk" if is_cjk_ref else "latin"
    if is_cjk_ref and not HAS_JIEBA:
        notes.append("参考字幕为中文且 jieba 未安装，退化单字对齐（精度略降）")

    ref_toks = [sync_cue_tokens(c["text"], channel) for c in ref_entries]
    tgt_toks = [sync_cue_tokens(c["text"], channel) for c in tgt_entries]

    ref_seq: List[str] = []
    ref_tok2cue: List[int] = []
    for j, wl in enumerate(ref_toks):
        for w in wl:
            ref_seq.append(w)
            ref_tok2cue.append(j)
    tgt_seq: List[str] = []
    for i, wl in enumerate(tgt_toks):
        for w in wl:
            tgt_seq.append(w)
    if not ref_seq or not tgt_seq:
        return None

    # 全局词级对齐：目标词元索引 → 参考词元索引
    sm = difflib.SequenceMatcher(None, tgt_seq, ref_seq, autojunk=False)
    map_t2r = [-1] * len(tgt_seq)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            map_t2r[blk.a + k] = blk.b + k

    ref_range: List[Tuple[int, int]] = []
    pos = 0
    for wl in ref_toks:
        ref_range.append((pos, pos + len(wl) - 1))
        pos += len(wl)

    # 逐目标 cue 反查映射
    aligns: List[Optional[dict]] = [None] * len(tgt_entries)
    pos = 0
    for i, wl in enumerate(tgt_toks):
        n = len(wl)
        if n:
            a0, a1 = pos, pos + n - 1
            ok = [map_t2r[k] for k in range(a0, a1 + 1) if map_t2r[k] >= 0]
            if ok:
                b0, b1 = min(ok), max(ok)
                j0, j1 = ref_tok2cue[b0], ref_tok2cue[b1]
                aligns[i] = {
                    "j0": j0, "j1": j1,
                    "o0": b0 - ref_range[j0][0], "n0": max(1, len(ref_toks[j0])),
                    "o1": b1 - ref_range[j1][0], "n1": max(1, len(ref_toks[j1])),
                    "cov": len(ok) / n,
                }
        pos += n

    mapped = [i for i, m in enumerate(aligns) if m]
    if not mapped:
        return None
    coverage = len(mapped) / len(tgt_entries)

    # 时间重建：参考 cue 内按词位分数插值（起于词前沿，止于词后沿）
    times: List[Optional[List[float]]] = [None] * len(tgt_entries)
    shifts: List[float] = []
    xs: List[float] = []
    ys: List[float] = []
    for i in mapped:
        m = aligns[i]
        rc0, rc1 = ref_entries[m["j0"]], ref_entries[m["j1"]]
        st = rc0["start"] + (rc0["end"] - rc0["start"]) * (m["o0"] / m["n0"])
        en = rc1["start"] + (rc1["end"] - rc1["start"]) * ((m["o1"] + 1) / m["n1"])
        if en <= st:
            en = st + 10.0
        times[i] = [float(st), float(en)]
        old_mid = (tgt_entries[i]["start"] + tgt_entries[i]["end"]) / 2.0
        xs.append(old_mid)
        ys.append((st + en) / 2.0)
        shifts.append(st - tgt_entries[i]["start"])

    # 兜底线性模型：新时间 ≈ a·原时间 + b（由已映射条目拟合）
    arr_x = np.array(xs, dtype=np.float64)
    arr_y = np.array(ys, dtype=np.float64)
    a_fb, _, resid_rms = sync_fit_linear(list(zip(xs, ys)))
    b_fb = float(np.mean(arr_y) - a_fb * np.mean(arr_x))
    for i in range(len(times)):
        if times[i] is None:
            s0 = float(tgt_entries[i]["start"])
            e0 = float(tgt_entries[i]["end"])
            times[i] = [a_fb * s0 + b_fb, max(a_fb * s0 + b_fb + 10.0, a_fb * e0 + b_fb)]

    # 防重叠收口
    for i in range(1, len(times)):
        if times[i][0] < times[i - 1][1]:
            mid = (times[i][0] + times[i - 1][1]) / 2.0
            times[i - 1][1] = max(times[i - 1][0] + 10.0, mid - 5.0)
            times[i][0] = max(times[i - 1][1] + 1.0, mid + 5.0)
        if times[i][1] <= times[i][0]:
            times[i][1] = times[i][0] + 10.0

    # 单调性违例（映射后参考 cue 索引应随时间递增）
    prev_j = -1
    violations = 0
    for i in mapped:
        if aligns[i]["j0"] < prev_j:
            violations += 1
        prev_j = aligns[i]["j1"]

    # 漂移证据：偏移量随时间轴的线性变化率
    arr_s = np.array(shifts, dtype=np.float64)
    k_drift = 0.0
    if len(mapped) >= 2 and float(np.std(arr_x)) > 0:
        k_drift = float(np.polyfit(arr_x, arr_s, 1)[0])

    # 置信度：覆盖率 + 单调性 + 偏移一致性
    if coverage >= 0.9:
        conf = 0.55
    elif coverage >= 0.7:
        conf = 0.4
    elif coverage >= 0.5:
        conf = 0.25
    else:
        conf = 0.1
    if violations == 0:
        conf += 0.2
    elif violations <= max(2, len(mapped) // 200):
        conf += 0.1
    shift_p95 = float(np.percentile(np.abs(arr_s), 95))
    if shift_p95 < 300:
        conf += 0.1
    conf = max(0.05, min(0.95, conf))

    return {
        "times": [(int(round(s)), int(round(e))) for s, e in times],
        "coverage": coverage, "mapped": len(mapped), "total": len(tgt_entries),
        "violations": violations, "shift_median": float(np.median(arr_s)),
        "shift_p95": shift_p95, "k_drift": k_drift, "confidence": conf,
        "fallback_used": len(mapped) < len(tgt_entries), "notes": notes,
    }


def _sync_collect_subtitle_paths() -> Optional[List[str]]:
    """交互式收集要校正的字幕文件（支持 Finder 拖入多个）"""
    print("\n📄 请拖入要校正的字幕文件 (.srt / .ass / .ssa)，可连续拖入多个，输入 done 开始：")
    sub_paths: List[str] = []
    while True:
        raw = input(f"  第 {len(sub_paths) + 1} 个字幕路径 (输入 done 开始 / q 取消): ").strip()
        if raw.lower() == "q":
            return None
        if raw.lower() == "done":
            if not sub_paths:
                print("⚠️ 至少需要一个字幕文件！")
                continue
            return sub_paths
        try:
            candidates = shlex.split(raw)
        except ValueError:
            candidates = [clean_cli_path(raw)]
        for item in candidates:
            p = clean_cli_path(item)
            if os.path.isfile(p) and os.path.splitext(p)[1].lower() in (".srt", ".ass", ".ssa"):
                sub_paths.append(p)
                print(f"    ✓ 已添加 [{len(sub_paths)}]: {os.path.basename(p)}")
            else:
                print(f"    ❌ 跳过（不存在或非 srt/ass/ssa）: {p}")


def _sync_write_result(sp: str, new_entries: List[dict], sub_format: str, enc: str, newline: str) -> str:
    """将校正结果写入 <原名>_synced 文件（ASS 自动格式化时间戳字段，原文件不动）"""
    if sub_format == "ass":
        for ne in new_entries:
            ne["_start_raw"] = format_ass_time(ne["start"])
            ne["_end_raw"] = format_ass_time(ne["end"])
    base_dir = os.path.dirname(sp)
    stem, ext = os.path.splitext(os.path.basename(sp))
    out_path = os.path.join(base_dir, f"{stem}_synced{ext}")
    write_subtitle_file(sp, out_path, new_entries, sub_format, enc, newline)
    return out_path


def _sync_run_asr_mode() -> None:
    """模式 1：视频音轨对齐（VAD 互相关粗对齐 + ASR 语义检查点精修）"""
    video_path = prompt_file_path("👉 请拖入或输入视频文件路径")
    if not video_path:
        return

    sub_paths = _sync_collect_subtitle_paths()
    if not sub_paths:
        return

    cp_choice = input("\n🎯 语义检查点数量 [回车=6，输入 10 提高长片置信度]: ").strip()
    checkpoint_n = 10 if cp_choice == "10" else 6

    manual_offset_ms: Optional[float] = None
    applied_any = False

    for sp in sub_paths:
        try:
            entries, sub_format, enc, newline = parse_subtitle_file(sp)
        except Exception as e:
            print(f"❌ 解析失败 {os.path.basename(sp)}: {e}")
            continue
        if not entries:
            print(f"⚠️ 未从 {os.path.basename(sp)} 解析到字幕条目，跳过。")
            continue

        print("\n" + "=" * 55)
        print(f"📄 正在分析: {os.path.basename(sp)}（{len(entries)} 条 {sub_format.upper()}, 编码 {enc}）")
        result = analyze_sync_offset(video_path, entries, checkpoint_n=checkpoint_n,
                                     manual_offset_ms=manual_offset_ms)
        for nt in result["notes"]:
            print(f"   · {nt}")

        a, b, conf = result["a"], result["b_ms"], result["confidence"]
        sample = entries[min(3, len(entries) - 1)]
        print(f"\n📊 结果: {'帧率漂移模型 a={:.5f}'.format(a) if result.get('is_drift') else '恒定偏移模型'} | 置信度 {conf:.2f}")
        print(f"   {format_offset_direction(b)}")
        s_new = a * sample["start"] + b
        e_new = a * sample["end"] + b
        print(f"   预览: {format_srt_time(sample['start'])} → {format_srt_time(int(s_new))} ~ {format_srt_time(int(e_new))}")
        print(f"        「{str(sample['text'])[:24]}」")

        # 低置信兜底：不同剪辑版本的字幕无法用线性模型修复
        if conf < 0.45:
            print("\n⚠️ 置信度较低——两个字幕可能不是同一剪辑版本（如加长版 vs 公映版）。")
            choice = input("👉 [1] 手动输入偏移量(秒,正数=字幕延后)  [2] 仍按当前结果应用  [q] 跳过该文件: ").strip()
            if choice == "1":
                try:
                    manual_offset_ms = float(input("👉 请输入偏移量(秒): ").strip()) * 1000.0
                except ValueError:
                    print("⚠️ 输入无效，跳过该文件。")
                    continue
                result = analyze_sync_offset(video_path, entries, checkpoint_n=checkpoint_n,
                                             manual_offset_ms=manual_offset_ms)
                for nt in result["notes"]:
                    print(f"   · {nt}")
                a, b, conf = result["a"], result["b_ms"], result["confidence"]
                print(f"📊 重新分析: 置信度 {conf:.2f} | {format_offset_direction(b)}")
            elif choice == "2":
                pass
            else:
                print("⏭️ 已跳过该文件。")
                continue

        if not prompt_yes_no("\n💾 是否将校正结果写入新文件（原文件不动）？", default=True):
            print("⏭️ 未写回。")
            continue

        new_entries = transform_subtitle_entries(entries, a, b)
        out_path = _sync_write_result(sp, new_entries, sub_format, enc, newline)
        print(f"✅ 已写入: {out_path}")
        applied_any = True

    if applied_any:
        print("\n🎉 全部处理完成！")


def _sync_run_reference_mode() -> None:
    """模式 2：参考字幕对齐（用已同步字幕的时间戳修正目标字幕，无需视频）"""
    ref_path = prompt_file_path("👉 请拖入参考字幕（已与视频同步的那份）")
    if not ref_path:
        return
    try:
        ref_entries, ref_fmt, ref_enc, _ = parse_subtitle_file(ref_path)
    except Exception as e:
        print(f"❌ 解析参考字幕失败: {e}")
        return
    if not ref_entries:
        print("⚠️ 参考字幕中未解析到字幕条目。")
        return

    sub_paths = _sync_collect_subtitle_paths()
    if not sub_paths:
        return

    ref_lang = "中文" if sync_is_cjk_subtitle(ref_entries) else "英文/西文"
    print(f"\n🧭 参考字幕: {os.path.basename(ref_path)}（{len(ref_entries)} 条 {ref_fmt.upper()} | {ref_lang}）")

    applied_any = False
    for sp in sub_paths:
        try:
            entries, sub_format, enc, newline = parse_subtitle_file(sp)
        except Exception as e:
            print(f"❌ 解析失败 {os.path.basename(sp)}: {e}")
            continue
        if not entries:
            print(f"⚠️ 未从 {os.path.basename(sp)} 解析到字幕条目，跳过。")
            continue

        print("\n" + "=" * 55)
        print(f"📄 正在对齐: {os.path.basename(sp)}（{len(entries)} 条 {sub_format.upper()}, 编码 {enc}）")
        result = sync_align_times_to_reference(ref_entries, entries)
        if result is None:
            print("❌ 无法建立词级映射——两份字幕没有共同语言或共同文本。")
            print("   （若目标字幕另一语言版本存在，请换用该版本；或改用模式 1 视频音轨对齐）")
            continue
        for nt in result["notes"]:
            print(f"   · {nt}")

        print(f"   · 映射覆盖: {result['mapped']}/{result['total']} ({result['coverage'] * 100:.1f}%) | 单调违例: {result['violations']}")
        print(f"   · 中位偏移: {result['shift_median']:+.0f}ms | 偏移幅差 p95: {result['shift_p95']:.0f}ms")
        if abs(result["k_drift"]) > 1e-6:
            print(f"   · 时间轴漂移率: {result['k_drift']:.6f}（每分钟约 {result['k_drift'] * 60000:.0f}ms）——已逐条继承参考时间戳")
        if result["fallback_used"]:
            print(f"   · {result['total'] - result['mapped']} 条未匹配 cue 已按线性模型兜底")

        conf = result["confidence"]
        sample_idx = min(3, len(entries) - 1)
        s_old, e_old = entries[sample_idx]["start"], entries[sample_idx]["end"]
        s_new, e_new = result["times"][sample_idx]
        print(f"\n📊 结果: 参考字幕对齐（逐条映射） | 置信度 {conf:.2f}")
        print(f"   预览: {format_srt_time(s_old)} → {format_srt_time(s_new)} ~ {format_srt_time(e_new)}")
        print(f"        「{str(entries[sample_idx]['text'])[:24]}」")

        if conf < 0.45:
            print("\n⚠️ 置信度较低——映射覆盖不足或两份字幕可能不是同一剪辑版本。")
            if not prompt_yes_no("⚠️ 仍按当前结果写入新文件？", default=False):
                print("⏭️ 已跳过该文件。")
                continue
        elif not prompt_yes_no("\n💾 是否将校正结果写入新文件（原文件不动）？", default=True):
            print("⏭️ 未写回。")
            continue

        new_entries = [{**e, "start": t[0], "end": t[1]} for e, t in zip(entries, result["times"])]
        out_path = _sync_write_result(sp, new_entries, sub_format, enc, newline)
        print(f"✅ 已写入: {out_path}")
        applied_any = True

    if applied_any:
        print("\n🎉 全部处理完成！")


@register_action("5", "字幕同步", "字幕时间轴校正：视频音轨对齐 / 参考字幕对齐 (.srt/.ass/.ssa)")
def action_sync_subtitles() -> None:
    print("\n" + "-" * 55)
    print("⏱️ 【5. 字幕自动同步校正】")
    print("\n🎯 请选择对齐模式：")
    print("  [1] 视频音轨对齐（拖入视频，VAD 互相关 + ASR 语义检查点精修）")
    print("  [2] 参考字幕对齐（无需视频，用一份已同步字幕的时间戳逐条修正，秒级完成）")
    mode = input("👉 请输入编号 [1-2] (默认 1): ").strip()
    if mode == "2":
        _sync_run_reference_mode()
    else:
        _sync_run_asr_mode()


# ==============================================================================
# 主菜单循环入口
# ==============================================================================

def main() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("❌ 未检测到 ffmpeg 或 ffprobe，请先确认已正确安装并加入 PATH。")
        sys.exit(1)

    while True:
        print("\n" + "=" * 55)
        print("🛠️  音视频工具箱 (Media Toolbox)")
        print("=" * 55)
        for key, action in MENU_REGISTRY.items():
            print(f"  [{key}] {action.title:<8} - {action.description}")
        print("  [0] 退出程序")
        print("=" * 55)

        choice = input("👉 请选择功能编号: ").strip()
        if choice in ("0", "q", "exit"):
            print("👋 已退出工具箱。")
            break

        action = MENU_REGISTRY.get(choice)
        if not action:
            print("⚠️ 无效的选项，请重新输入。")
            continue

        try:
            action.handler()
        except KeyboardInterrupt:
            print("\n⚠️ 操作已中断，返回主菜单。")
        except Exception as e:
            print(f"\n❌ 执行出错: {e}")


if __name__ == "__main__":
    main()