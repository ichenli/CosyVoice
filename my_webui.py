import os

# 必须在 import torch 之前设置，否则 MPS 初始化时已忽略
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'
os.environ['MODELSCOPE_CACHE'] = os.path.expanduser('~/.cache/modelscope')
os.environ['MODELSCOPE_OFFLINE'] = '1'

import re
import sys
import json
import time
import shutil
import tempfile
import subprocess
import argparse
import numpy as np
import torch
import torchaudio

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, 'third_party/Matcha-TTS'))

import gradio as gr
from cosyvoice.cli.cosyvoice import AutoModel

# ── 配置持久化 ────────────────────────────────────────────────

CONFIG_FILE = os.path.join(ROOT_DIR, '.my_webui_config.json')
PROFILES_DIR = os.path.join(ROOT_DIR, '.voice_profiles')
os.makedirs(PROFILES_DIR, exist_ok=True)


# ── 运行日志（进程 stdout/stderr）──────────────────────────────
# 平台（kaoyan-ai-platform 的 /api/tools）启动本脚本时，会把本进程的
# stdout/stderr 重定向到 TOOL_LOG_FILE；命令行直接启动时由 install_log_tee()
# 写同一个文件。页面上的「运行日志」读的就是这一份，与平台侧看到的一致。
TOOL_LOG_DIR = os.path.expanduser('~/.kaoyan-ai-platform/tool_logs')
TOOL_LOG_FILE = os.path.join(TOOL_LOG_DIR, 'cosyvoice.log')
_STARTED_AT = time.time()


def read_process_log(tail: int = 200) -> str:
    """读运行日志尾部给页面用。

    只读、不轮询：展开面板或点「刷新」时拉一次。日志是流式追加的，自动刷新会
    让整页不停重排（而且真正看日志的场合通常就那几秒），宁可手动点一下。
    """
    if not os.path.exists(TOOL_LOG_FILE):
        return (f'暂无日志文件：\n{TOOL_LOG_FILE}\n\n'
                '由平台启动或命令行直接启动后会自动写入。')
    try:
        with open(TOOL_LOG_FILE, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
    except OSError as e:
        return f'读取日志失败：{e}'

    body = ''.join(lines[-tail:]).rstrip()
    if not body:
        return f'{TOOL_LOG_FILE}\n\n（日志为空，进程刚启动时还没有输出）'

    mtime = os.path.getmtime(TOOL_LOG_FILE)
    stamp = time.strftime('%H:%M:%S', time.localtime(mtime))
    head = f'// {TOOL_LOG_FILE} · 最后写入 {stamp}'
    if mtime < _STARTED_AT - 5:
        # 手动启动时文件可能还是上一次运行留下的：不标出来就会当成这次的日志看
        head += ' · 早于本次启动，可能是上一次运行留下的'
    return f'{head}\n\n{body}'


class _Tee:
    """把写到 stdout/stderr 的内容同时落一份到日志文件。"""

    def __init__(self, stream, fh):
        self._stream = stream
        self._fh = fh

    def write(self, data):
        self._stream.write(data)
        try:
            self._fh.write(data)
            self._fh.flush()
        except Exception:
            pass                      # 日志写失败不能影响合成
        return len(data)

    def flush(self):
        self._stream.flush()
        try:
            self._fh.flush()
        except Exception:
            pass

    def isatty(self):
        return self._stream.isatty()


def install_log_tee():
    """命令行直接启动时，把 stdout/stderr 也写进 TOOL_LOG_FILE。

    平台启动时本进程的 stdout 已经被重定向到该文件（不是终端），此时再 tee 一次
    会把同一段输出写两遍——所以只接管「stdout 是终端」的情况。
    """
    if not sys.stdout.isatty():
        return
    try:
        os.makedirs(TOOL_LOG_DIR, exist_ok=True)
        fh = open(TOOL_LOG_FILE, 'a', encoding='utf-8', errors='replace', buffering=1)
    except OSError:
        return
    sys.stdout = _Tee(sys.stdout, fh)
    sys.stderr = _Tee(sys.stderr, fh)


# 高级推理参数默认值（与 cosyvoice3.yaml 出厂值一致）
ADV_DEFAULTS = {
    'cfg_rate': 0.7,      # flow CFG 强度：↑更贴参考音色但更生硬，↓更自然
    'top_p': 0.8,         # LLM 核采样：↑更多变鲜活，↓更稳定平淡
    'top_k': 25,          # LLM 候选数上限
    'tau_r': 0.1,         # 重复抑制阈值：↑减少结巴/重复词
    'n_timesteps': 10,    # flow 匹配步数：↑音质更好、更慢
    'hop_min': 50,        # 流式最小分块（token）
    'hop_max': 100,       # 流式最大分块（token）
    'stream': True,       # 流式合成：关闭可提升整体连贯性，但延迟更高
}


def load_config():
    default = {'profiles': [], 'speed': 1.0, 'advanced': dict(ADV_DEFAULTS)}
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, encoding='utf-8') as f:
                saved = json.load(f)
            adv = dict(ADV_DEFAULTS)
            adv.update(saved.get('advanced') or {})
            default.update(saved)
            default['advanced'] = adv
        except Exception:
            pass
    return default


def save_config(cfg):
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


# ── 工具函数 ──────────────────────────────────────────────────

REF_TARGET_SR = 24000


def convert_to_wav(audio_path):
    """把任意格式（wav / m4a / mp3 / flac…）的参考音频转成单声道 PCM wav。

    必须保留 24kHz：CosyVoice 的 prompt mel 特征按 24kHz 提取（flow 的音色条件）。
    若在这里压成 16kHz，24k 特征只能由 16k 上采样得到，8kHz 以上全是空的，
    克隆结果就会发闷、缺齿音和气声，和原声差距明显。
    也不做任何 EQ / 压缩：参考音频越接近原始录音，音色越贴。

    返回 (wav_path, is_temp)：is_temp=True 时 wav_path 是本函数新建的临时文件，
    调用方复制到正式位置后必须删除；失败降级时返回原文件且 is_temp=False。
    """
    if audio_path is None:
        return None, False

    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    tmp.close()

    cmd = [
        'ffmpeg', '-y',
        '-i', audio_path,
        '-ar', str(REF_TARGET_SR),
        '-ac', '1',
        '-c:a', 'pcm_s16le',
        tmp.name,
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return tmp.name, True
    except (subprocess.CalledProcessError, OSError) as e:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
        detail = (e.stderr.decode(errors='ignore')[-500:]
                  if isinstance(e, subprocess.CalledProcessError) else str(e))
        print(f'FFmpeg 处理音频失败: {detail}')
        return audio_path, False  # 失败时降级返回原文件


# ── 断句辅助 ──────────────────────────────────────────────────

_SENT_END_RE = re.compile(r'(?<=[。！？…])')
# 段落分隔：一个或多个空行
_PARA_SEP_RE = re.compile(r'\n\s*\n+')
# 每段合成单元的目标字数上限（超出则按句末拆分）
_PARA_MAX_CHARS = 80


_PAUSE_RE = re.compile(r'\[PAUSE:(\d+(?:\.\d+)?)\]')


def split_sentences_for_tts(text: str, min_chars: int = 10) -> list:
    """
    先按段落（空行）拆分，再对过长段落按句末标点细分。
    - 段落作为基本合成单元，保留段落内的韵律连贯性
    - 段落超过 _PARA_MAX_CHARS 字时按句末标点继续拆分
    - 过短的片段（< min_chars 字）合并到上一单元
    - [PAUSE:N] 标记会作为特殊 token 原样保留，不参与合并
    """
    paragraphs = [p.strip() for p in _PARA_SEP_RE.split(text) if p.strip()]
    if not paragraphs:
        return [text.strip()] if text.strip() else []

    # 先在每个段落内按 [PAUSE:N] 拆出静音标记（兼容未用空行分隔的情况）
    expanded = []
    for para in paragraphs:
        if _PAUSE_RE.search(para):
            parts = re.split(r'(\[PAUSE:\d+(?:\.\d+)?\])', para)
            expanded.extend(p.strip() for p in parts if p.strip())
        else:
            expanded.append(para)
    paragraphs = expanded

    units = []
    for para in paragraphs:
        # [PAUSE:N] 标记独立成一个单元，不拆分、不合并
        if _PAUSE_RE.fullmatch(para):
            units.append(para)
            continue
        if len(para) <= _PARA_MAX_CHARS:
            units.append(para)
        else:
            # 段落过长：按句末标点拆句
            parts = [p.strip() for p in _SENT_END_RE.split(para) if p.strip()]
            units.extend(parts)

    # 合并过短片段（跳过 [PAUSE:N] 标记）
    # 优先拼到上一句；若是第一句则拼到下一句（先暂存，下一轮合并）
    result = []
    for u in units:
        if _PAUSE_RE.fullmatch(u):
            result.append(u)
        elif len(u) < min_chars and not _PAUSE_RE.fullmatch(u):
            if result and not _PAUSE_RE.fullmatch(result[-1]):
                result[-1] += u   # 拼到上一句
            else:
                result.append(u)  # 暂存，下一轮会被后面的句子吸收
        elif result and len(result[-1]) < min_chars and not _PAUSE_RE.fullmatch(result[-1]):
            result[-1] += u       # 上一句太短，把当前句接上去
        else:
            result.append(u)
    return result or ([text.strip()] if text.strip() else [])


# ── 全局变量（在 __main__ 中初始化）─────────────────────────

cosyvoice = None
sample_rate = 24000
config = load_config()
current_model_key = None


def detect_available_models():
    """扫描 pretrained_models 下可用的 CosyVoice 3 模型目录。

    仅识别 cosyvoice3.yaml——CosyVoice2 的 flow/llm 在 Apple MPS 上数值不可用，
    且两代语音 token 码本不通用，已从本 webui 下线（权重目录留着也不影响）。
    """
    models = {}
    base = os.path.join(ROOT_DIR, 'pretrained_models')
    if os.path.isdir(base):
        for d in sorted(os.listdir(base)):
            p = os.path.join(base, d)
            if not os.path.isdir(p):
                continue
            if os.path.exists(os.path.join(p, 'cosyvoice3.yaml')):
                models[f'CosyVoice 3 · {d}'] = p
    return models


AVAILABLE_MODELS = detect_available_models()


def load_model(model_key):
    """加载/切换模型：卸载旧实例释放内存 → 加载新模型 → 同步高级参数"""
    global cosyvoice, sample_rate, current_model_key
    if model_key not in AVAILABLE_MODELS:
        raise ValueError(f'未知模型: {model_key}')

    old = cosyvoice
    cosyvoice = None
    current_model_key = None
    if old is not None:
        try:
            del old.model
            del old.frontend
        except Exception:
            pass
        del old
    import gc
    gc.collect()
    try:
        torch.mps.empty_cache()
    except Exception:
        pass
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

    cosyvoice = AutoModel(model_dir=AVAILABLE_MODELS[model_key])
    sample_rate = cosyvoice.sample_rate
    current_model_key = model_key

    # 新实例立即同步当前高级参数
    apply_advanced_to_model(config.get('advanced') or dict(ADV_DEFAULTS))


# ── 业务逻辑 ──────────────────────────────────────────────────

def get_profile_names():
    return [p['name'] for p in config['profiles']]


def get_profile(name):
    return next((p for p in config['profiles'] if p['name'] == name), None)



def add_profile(name, audio_file, ref_text):
    name = (name or '').strip()
    if not name:
        return gr.update(), gr.update(), '请输入音色名称'
    if audio_file is None:
        return gr.update(), gr.update(), '请上传参考音频'

    wav_path, wav_is_temp = convert_to_wav(audio_file)
    stored = os.path.join(PROFILES_DIR, f'{name}.wav')
    try:
        shutil.copy(wav_path, stored)
    finally:
        # 转码临时文件用完即删；失败降级返回的原始上传文件不能动
        if wav_is_temp:
            try:
                os.remove(wav_path)
            except OSError:
                pass

    profile = {'name': name, 'audio_path': stored, 'ref_text': (ref_text or '').strip()}
    existing = [p for p in config['profiles'] if p['name'] == name]
    if existing:
        idx = config['profiles'].index(existing[0])
        config['profiles'][idx] = profile
    else:
        config['profiles'].append(profile)
    save_config(config)

    names = get_profile_names()
    return gr.update(choices=names, value=name), gr.update(visible=False), f'已保存音色「{name}」'


def delete_profile(name):
    if not name:
        return gr.update(), '请先选择一个音色'
    config['profiles'] = [p for p in config['profiles'] if p['name'] != name]
    save_config(config)
    stored = os.path.join(PROFILES_DIR, f'{name}.wav')
    if os.path.exists(stored):
        os.remove(stored)
    names = get_profile_names()
    new_val = names[0] if names else None
    return gr.update(choices=names, value=new_val), f'已删除「{name}」'


_COMMA_JUDGMENT_RE = re.compile(r'，(排除|错误|正确|故排除|所以排除|因此排除)([。！])')


def _normalize_tts_text(text: str) -> str:
    """修正 TTS 易误读的歧义结构：「，评判词。」→「，所以{词}。」"""
    return _COMMA_JUDGMENT_RE.sub(lambda m: f'，所以{m.group(1)}{m.group(2)}', text)


def apply_advanced_to_model(adv):
    """把高级参数直接写到已加载的模型实例上（无需重启），返回 (是否全部成功, 说明文本)"""
    if cosyvoice is None or getattr(cosyvoice, 'model', None) is None:
        return False, '模型未加载，参数已保存，下次启动生效'

    m = cosyvoice.model
    applied, failed = [], []

    cfg_rate = float(adv.get('cfg_rate', ADV_DEFAULTS['cfg_rate']))
    top_p = float(adv.get('top_p', ADV_DEFAULTS['top_p']))
    top_k = int(adv.get('top_k', ADV_DEFAULTS['top_k']))
    tau_r = float(adv.get('tau_r', ADV_DEFAULTS['tau_r']))
    n_timesteps = int(adv.get('n_timesteps', ADV_DEFAULTS['n_timesteps']))
    hop_min = int(adv.get('hop_min', ADV_DEFAULTS['hop_min']))
    hop_max = int(adv.get('hop_max', ADV_DEFAULTS['hop_max']))
    if hop_min > hop_max:
        hop_min, hop_max = hop_max, hop_min

    # 1) flow CFG 强度：每次推理都从该属性读取（flow_matching.py:117）
    try:
        m.flow.decoder.inference_cfg_rate = cfg_rate
        applied.append(f'cfg={cfg_rate:.2f}')
    except Exception as e:
        failed.append(f'cfg({e})')

    # 2) LLM 采样：sampling 是 hyperpyyaml 生成的 functools.partial，改 keywords 即时生效
    try:
        s = getattr(m.llm, 'sampling', None)
        kw = getattr(s, 'keywords', None)
        if kw is None:
            raise RuntimeError('sampling 非 partial')
        kw.update({'top_p': top_p, 'top_k': top_k, 'tau_r': tau_r})
        applied.append(f'top_p={top_p:.2f} top_k={top_k} tau_r={tau_r:.2f}')
    except Exception as e:
        failed.append(f'sampling({e})')

    # 3) flow 匹配步数：flow.py 通过 getattr(self, 'n_timesteps', 10) 读取
    try:
        m.flow.n_timesteps = n_timesteps
        applied.append(f'steps={n_timesteps}')
    except Exception as e:
        failed.append(f'steps({e})')

    # 4) 流式分块粒度（token hop）
    try:
        m.token_min_hop_len = hop_min
        m.token_max_hop_len = hop_max
        applied.append(f'hop={hop_min}-{hop_max}')
    except Exception as e:
        failed.append(f'hop({e})')

    msg = '已生效：' + ' · '.join(applied)
    if failed:
        msg += ' ｜ 失败：' + '；'.join(failed)
    return not failed, msg


def apply_advanced_ui(cfg_rate, top_p, top_k, tau_r, n_timesteps, hop_min, hop_max, stream):
    """UI 回调：保存到配置文件并即时应用到当前模型实例"""
    adv = {
        'cfg_rate': float(cfg_rate),
        'top_p': float(top_p),
        'top_k': int(top_k),
        'tau_r': float(tau_r),
        'n_timesteps': int(n_timesteps),
        'hop_min': int(hop_min),
        'hop_max': int(hop_max),
        'stream': bool(stream),
    }
    config['advanced'] = adv
    save_config(config)
    ok, msg = apply_advanced_to_model(adv)
    return f"{'✅' if ok else '⚠️'} {msg}"


def reset_advanced_ui():
    """恢复出厂默认值并立即应用"""
    config['advanced'] = dict(ADV_DEFAULTS)
    save_config(config)
    ok, msg = apply_advanced_to_model(config['advanced'])
    d = ADV_DEFAULTS
    return (
        gr.update(value=d['cfg_rate']),
        gr.update(value=d['top_p']),
        gr.update(value=d['top_k']),
        gr.update(value=d['tau_r']),
        gr.update(value=d['n_timesteps']),
        gr.update(value=d['hop_min']),
        gr.update(value=d['hop_max']),
        gr.update(value=d['stream']),
        f"{'✅' if ok else '⚠️'} 已恢复默认 · {msg}",
    )


def generate(tts_text, profile_name, speed, instruct_preset_val, instruct_text):
    """生成器：逐步 yield (audio_path_or_None, status_text, log_text)，支持 Gradio 流式更新"""
    tts_text = _normalize_tts_text((tts_text or '').strip())
    if not tts_text:
        yield None, '请输入要合成的文本', ''
        return

    if cosyvoice is None:
        yield None, '模型未加载（可能正在切换），请稍候...', ''
        return

    profile = get_profile(profile_name)
    if not profile:
        yield None, '请先在左侧添加参考音色', ''
        return

    audio_path = profile['audio_path']
    ref_text = (profile.get('ref_text') or '').strip()

    # 更新配置中的语速
    config['speed'] = speed
    save_config(config)

    # 解析最终的语气描述文本：
    # - 如果用户自定义了文本（不属于任何 preset 值），优先用自定义文本
    # - 否则用当前选中的 preset 值（避免 instruct_text 因异步事件未更新的竞态问题）
    text_val = (instruct_text or '').strip()
    preset_values = set(INSTRUCT_PRESETS.values())
    if text_val and text_val not in preset_values:
        resolved_instruct = text_val
    else:
        resolved_instruct = INSTRUCT_PRESETS.get(instruct_preset_val, '')

    logs = []

    # 高级推理参数（来自配置文件，可由 UI / API 热更新）
    adv = dict(ADV_DEFAULTS)
    adv.update(config.get('advanced') or {})

    try:
        use_instruct = bool(resolved_instruct)

        # 每次合成前把高级参数同步到模型实例，保证 UI/API 改动即时生效
        adv_ok, adv_msg = apply_advanced_to_model(adv)
        logs.append(f'参数：{adv_msg}')

        # CosyVoice3 要求 prompt_text 包含 <|endofprompt|>
        from cosyvoice.cli.cosyvoice import CosyVoice3
        if isinstance(cosyvoice, CosyVoice3) and '<|endofprompt|>' not in ref_text:
            ref_text = 'You are a helpful assistant.<|endofprompt|>' + ref_text

        # CosyVoice3 instruct2 模式同样要求语气文本（作为 prompt_text）包含 <|endofprompt|>，
        # 缺失会触发 llm.py 的断言：'<|endofprompt|> not detected in CosyVoice3 text or prompt_text'
        if use_instruct and isinstance(cosyvoice, CosyVoice3) and '<|endofprompt|>' not in resolved_instruct:
            resolved_instruct = 'You are a helpful assistant. ' + resolved_instruct + '<|endofprompt|>'

        # 预计算音色嵌入（只提取一次参考音频特征，后续各分句复用）
        logs.append('正在提取音色特征...')
        yield None, '合成中...', '\n'.join(logs)

        _SPK_ID = '__webui_current_spk__'
        cosyvoice.add_zero_shot_spk(ref_text, audio_path, _SPK_ID)

        # 按句末标点拆句，逐句独立合成，避免相邻句首尾词连读错误
        sentences = split_sentences_for_tts(tts_text)
        logs.append(f'共 {len(sentences)} 个合成单元，开始逐段合成...')
        yield None, '合成中...', '\n'.join(logs)

        # CosyVoice3 默认用流式输出（stream=True），让模型增量解码机制充分发挥；
        # 高级参数里可关闭以换取更好的整体连贯性
        from cosyvoice.cli.cosyvoice import CosyVoice3 as _CV3
        use_stream = bool(adv.get('stream', True)) and isinstance(cosyvoice, _CV3)

        # all_segments: 列表，每项是 Tensor（已合成的音频），pause 先存 float 秒数
        all_segments = []
        pause_secs_list = []  # (index, secs) 待填充的静音占位
        tts_count = sum(1 for s in sentences if not _PAUSE_RE.fullmatch(s))
        done_count = 0
        for i, sent in enumerate(sentences):
            # [PAUSE:N] 标记 → 先记录秒数，等拿到第一段音频后再生成正确形状的静音
            m = _PAUSE_RE.fullmatch(sent)
            if m:
                pause_secs = float(m.group(1))
                pause_secs_list.append((len(all_segments), pause_secs))
                all_segments.append(None)  # 占位
                logs.append(f'[{i+1}/{len(sentences)}] ⏸ 静音 {pause_secs}s')
                yield None, f'合成中 {done_count}/{tts_count}...', '\n'.join(logs)
                continue

            done_count += 1
            preview = sent[:30] + ('...' if len(sent) > 30 else '')
            logs.append(f'[{i+1}/{len(sentences)}] {preview}')
            yield None, f'合成中 {done_count}/{tts_count}...', '\n'.join(logs)

            if use_instruct:
                sent_chunks = list(cosyvoice.inference_instruct2(
                    sent, resolved_instruct, audio_path,
                    _SPK_ID, stream=use_stream, speed=speed
                ))
            else:
                sent_chunks = list(cosyvoice.inference_zero_shot(
                    sent, ref_text, audio_path,
                    _SPK_ID, stream=use_stream, speed=speed
                ))
            if sent_chunks:
                seg = torch.cat([c['tts_speech'] for c in sent_chunks], dim=-1)
                all_segments.append(seg)
            logs.append(f'  ✓ 第 {done_count} 段完成')
            yield None, f'合成中 {done_count}/{tts_count}...', '\n'.join(logs)

        # 过滤掉 None 占位，找到第一段真实音频，用它的形状生成静音
        real_segs = [s for s in all_segments if s is not None]
        if not real_segs:
            logs.append('❌ 生成失败，请重试')
            yield None, '生成失败，请重试', '\n'.join(logs)
            return

        ref_shape_prefix = real_segs[0].shape[:-1]  # 除最后一维的形状，通常是 (1,) 或 ()
        for idx, secs in pause_secs_list:
            n_samples = int(sample_rate * secs)
            all_segments[idx] = torch.zeros(*ref_shape_prefix, n_samples)

        audio = torch.cat(all_segments, dim=-1)

        # 成品直接落到桌面，避免留在系统临时目录被系统清理或无声累积。
        # 文件名带时间戳 + 短随机串，既不覆盖旧文件，也比 tmpXXXX.wav 好找。
        desktop_dir = os.path.expanduser('~/Desktop')
        os.makedirs(desktop_dir, exist_ok=True)
        out_path = os.path.join(
            desktop_dir,
            f'CosyVoice_{time.strftime("%Y%m%d_%H%M%S")}_{os.urandom(3).hex()}.wav',
        )
        torchaudio.save(out_path, audio, sample_rate)

        logs.append(f'✅ 生成完成 → {out_path}')
        yield out_path, '生成完成', '\n'.join(logs)

    except Exception as e:
        import traceback
        err_detail = traceback.format_exc()
        logs.append(f'❌ 错误：{e or type(e).__name__}\n{err_detail}')
        yield None, f'错误：{e or type(e).__name__}', '\n'.join(logs)


def _generate_sync(tts_text, profile_name, speed, instruct_preset_val, instruct_text):
    """API 调用用的同步包装：耗尽生成器，返回最终 (audio_path, status)"""
    audio_path, status = None, ''
    for audio_path, status, _ in generate(tts_text, profile_name, speed, instruct_preset_val, instruct_text):
        pass
    return audio_path, status


# ── CSS ───────────────────────────────────────────────────────

CSS = """
/* 隐藏 Gradio 底部版权 */
footer { display: none !important; }

/* 基础：固定最小宽度，防止缩放时布局跳动 */
html, body { height: 100%; overflow: auto; }

.gradio-container {
    background: #F4F5F7 !important;
    max-width: 100% !important;
    min-width: 1280px !important;
    padding: 0 !important;
    margin: 0 !important;
    height: 100vh !important;
    overflow: hidden !important;
    font-family: -apple-system, "PingFang SC", "SF Pro Text", "Helvetica Neue", sans-serif !important;
}

/* 顶部栏 */
#app-header {
    background: #FFFFFF;
    border-bottom: 1px solid #E4E7EE;
    padding: 14px 24px;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-shrink: 0;
}

#app-header p {
    margin: 0;
    font-size: 14px;
    font-weight: 500;
    color: #8A96A8;
    letter-spacing: 0.01em;
}

/* 主体三栏 */
#main-row {
    height: calc(100vh - 53px) !important;
    gap: 0 !important;
    flex-wrap: nowrap !important;
}

/* 右列固定宽不收缩；中列改为窄栏（原来的一半）；左列吃掉剩余空间 */
#main-row > #right-panel {
    flex: 0 0 clamp(400px, 30vw, 460px) !important;
}

#main-row > #left-panel {
    flex: 1 1 0 !important;
    min-width: 340px !important;
}

#main-row > #center-panel {
    flex: 0 0 clamp(320px, 24vw, 400px) !important;
    min-width: 0 !important;
}

/* 左列：模型 + 音色清单 */
#left-panel {
    background: #EAECF1 !important;
    border-right: 1px solid #D8DCE6 !important;
    padding: 18px 16px !important;
    overflow-y: auto !important;
    min-width: 340px !important;
    max-width: none !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
    justify-content: flex-start !important;
    align-content: flex-start !important;
}

/* 左侧直接子 block 不拉伸 */
#left-panel > .block,
#left-panel > .form,
#left-panel > div {
    flex: 0 0 auto !important;
    height: auto !important;
}

/* 音色+语速同行内部列 */
#profile-col .block, #speed-col .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

#speed-col {
    padding-left: 0 !important;
    margin-top: 10px !important;
}

/* 语气预设横排 */
#instruct-preset .wrap {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 5px !important;
}

#instruct-preset label {
    background: #FFFFFF !important;
    border: 1px solid #D0D5DD !important;
    border-radius: 20px !important;
    padding: 4px 10px !important;
    font-size: 12px !important;
    color: #4A5568 !important;
    cursor: pointer !important;
    transition: all 0.12s !important;
    width: auto !important;
    flex: 0 0 auto !important;
}

#instruct-preset label:has(input:checked) {
    background: #EBF2FF !important;
    border-color: #2563EB !important;
    color: #2563EB !important;
}

#left-panel .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

/* 中列：输入操作区（窄栏） */
#center-panel {
    background: #F4F5F7 !important;
    padding: 20px 18px !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 0 !important;
    overflow-y: auto !important;
}

/* 右列：合成结果区（固定宽，始终可见） */
#right-panel {
    background: #EAECF1 !important;
    border-left: 1px solid #D8DCE6 !important;
    padding: 18px 16px !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 0 !important;
    min-width: 400px !important;
    max-width: 460px !important;
    overflow-y: auto !important;
}

#right-panel > .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    flex: 0 0 auto !important;
    height: auto !important;
}

#right-panel .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

#right-panel .gr-row,
#right-panel .gr-column {
    gap: 4px !important;
}

/* 分组标签 */
.cfg-label {
    font-size: 11px !important;
    font-weight: 600 !important;
    color: #9AA3B0 !important;
    letter-spacing: 0.07em !important;
    text-transform: uppercase !important;
    margin: 0 0 5px 0 !important;
    line-height: 1.2 !important;
}

/* 分割线 */
.divider {
    height: 1px;
    background: #D8DCE6;
    margin: 10px 0;
}

/* 左侧所有 Gradio block 间距归零，不拉伸 */
#left-panel .block,
#left-panel .form,
#left-panel .gap {
    gap: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    flex: 0 0 auto !important;
    height: auto !important;
    min-height: unset !important;
}

#left-panel > .block > *,
#left-panel > * {
    margin-bottom: 0 !important;
    flex: 0 0 auto !important;
    height: auto !important;
}

/* 左侧行间距统一收紧 */
#left-panel .gr-group,
#left-panel .gr-row,
#left-panel .gr-column {
    gap: 4px !important;
}

#profile-col, #speed-col {
    gap: 4px !important;
}

/* 输入框通用 */
textarea, input[type="text"], input[type="number"] {
    background: #FFFFFF !important;
    border: 1px solid #D0D5DD !important;
    border-radius: 7px !important;
    color: #1A2335 !important;
    font-size: 13px !important;
    transition: border-color 0.15s !important;
}

textarea:focus, input:focus {
    border-color: #2563EB !important;
    outline: none !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.1) !important;
}

/* 合成文本大框 */
#tts-input textarea {
    font-size: 15px !important;
    line-height: 1.75 !important;
    color: #1A2335 !important;
    padding: 16px !important;
    background: #FFFFFF !important;
    border: 1px solid #D0D5DD !important;
    border-radius: 10px !important;
    min-height: 460px !important;
    resize: none !important;
}

#tts-input textarea:focus {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.08) !important;
}

/* 生成按钮 */
#gen-btn {
    background: #2563EB !important;
    border: none !important;
    border-radius: 8px !important;
    color: #fff !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    height: 48px !important;
    margin-top: 0 !important;
    cursor: pointer !important;
    transition: background 0.15s, transform 0.1s !important;
    letter-spacing: 0.01em !important;
}

/* 输入框+按钮 Group：透明背景、无边框 */
#input-group {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    gap: 10px !important;
    --layout-gap: 10px !important;
}

#input-group > *,
#input-group > div,
#input-group .block,
#input-group .form {
    margin: 0 !important;
    padding: 0 !important;
}

#gen-btn:hover { background: #1D55D4 !important; }
#gen-btn:active { transform: scale(0.99) !important; }

/* 生成中置灰：Gradio 给按钮加 disabled 属性，这两条覆盖上面的蓝底/hover，
   让用户一眼看出不可重复点击；交互禁用由事件链 gr.update(interactive=False) 负责。 */
#gen-btn[disabled], #gen-btn[disabled]:hover {
    background: #B8C4D3 !important;
    color: #F5F7FA !important;
    cursor: not-allowed !important;
    transform: none !important;
}

/* 状态文字 */
#status-msg { min-height: 22px !important; }

#status-msg p {
    font-size: 13px !important;
    color: #7A8FA8 !important;
    margin: 8px 0 0 !important;
}

/* 合成日志框与按钮间距 10px */
#log-box {
    margin-top: 10px !important;
}

#log-box textarea {
    font-family: 'SF Mono', 'Menlo', 'Consolas', monospace !important;
    font-size: 12px !important;
    color: #4A5568 !important;
    background: #F8F9FA !important;
    border: 1px solid #E4E7EE !important;
    border-radius: 8px !important;
    line-height: 1.65 !important;
    padding: 10px 12px !important;
    resize: none !important;
    min-height: 130px !important;
}

/* 运行日志（进程 stdout/stderr）面板 */
#proc-log-panel {
    margin-top: 10px !important;
    border: 1px solid #E4E7EE !important;
    border-radius: 10px !important;
    background: #FFFFFF !important;
    padding: 2px 12px 10px !important;
}

#proc-log-panel .label-wrap, #proc-log-panel .label-wrap span {
    font-size: 12px !important;
    font-weight: 600 !important;
    color: #4A5A6D !important;
}

#proc-log-box textarea {
    font-family: 'SF Mono', 'Menlo', 'Consolas', monospace !important;
    font-size: 11px !important;
    color: #4A5568 !important;
    background: #F8F9FA !important;
    border: 1px solid #E4E7EE !important;
    border-radius: 8px !important;
    line-height: 1.55 !important;
    padding: 8px 10px !important;
    resize: none !important;
    min-height: 120px !important;
}

#proc-log-refresh {
    margin-top: 6px !important;
}

/* 音频播放器 */
#audio-out { margin-top: 6px !important; }
#audio-out .block {
    background: #FFFFFF !important;
    border: 1px solid #D0D5DD !important;
    border-radius: 10px !important;
    padding: 8px !important;
}

/* 音色 Radio：清单可独立滚动，条数再多也不会把「添加音色」面板挤下去 */
#profile-radio .wrap {
    gap: 4px !important;
    max-height: min(46vh, 420px) !important;
    overflow-y: auto !important;
    padding-right: 4px !important;
}

#profile-radio label {
    background: #FFFFFF !important;
    border: 1px solid #D0D5DD !important;
    border-radius: 6px !important;
    padding: 7px 12px !important;
    font-size: 13px !important;
    color: #4A5568 !important;
    cursor: pointer !important;
    transition: all 0.12s !important;
    width: 100% !important;
}

#profile-radio label:has(input:checked) {
    background: #EBF2FF !important;
    border-color: #2563EB !important;
    color: #1D55D4 !important;
}

/* 模型版本选择（横向 pill） */
#model-radio .wrap {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
}

#model-radio label {
    background: #FFFFFF !important;
    border: 1px solid #D0D5DD !important;
    border-radius: 20px !important;
    padding: 5px 12px !important;
    font-size: 12px !important;
    color: #4A5568 !important;
    cursor: pointer !important;
    transition: all 0.12s !important;
    width: auto !important;
    flex: 0 0 auto !important;
}

#model-radio label:has(input:checked) {
    background: #2563EB !important;
    border-color: #2563EB !important;
    color: #FFFFFF !important;
}

#model-status p {
    font-size: 12px !important;
    color: #7A8FA8 !important;
    margin: 6px 0 0 !important;
}

/* 添加/删除按钮 */
/* 添加/删除按钮（同行，均分宽度） */
#profile-col .gr-row, #profile-col .row {
    flex-wrap: nowrap !important;
}

#add-btn, #del-btn {
    flex: 1 1 0 !important;
    min-width: 0 !important;
}

#add-btn button, #del-btn button {
    background: #FFFFFF !important;
    border: 1px solid #D0D5DD !important;
    border-radius: 6px !important;
    color: #6B7A8D !important;
    font-size: 12px !important;
    height: 32px !important;
    white-space: nowrap !important;
    padding: 0 8px !important;
    transition: border-color 0.12s !important;
}

#add-btn button:hover { border-color: #2563EB !important; color: #2563EB !important; }
#del-btn button:hover { border-color: #DC2626 !important; color: #DC2626 !important; }

/* 添加音色面板 */
#add-panel {
    background: #E2E5EC !important;
    border: 1px solid #D0D5DD !important;
    border-radius: 8px !important;
    padding: 14px !important;
    margin-top: 8px !important;
}

#add-panel .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 0 10px 0 !important;
}

#save-btn button {
    background: #2563EB !important;
    border: none !important;
    border-radius: 6px !important;
    color: #FFFFFF !important;
    font-size: 13px !important;
    height: 36px !important;
}

#save-btn button:hover { background: #1D55D4 !important; }

#cancel-btn button {
    background: transparent !important;
    border: 1px solid #D0D5DD !important;
    border-radius: 6px !important;
    color: #6B7A8D !important;
    font-size: 13px !important;
    height: 36px !important;
}
#cancel-btn button:hover { border-color: #9AA3B0 !important; color: #4A5568 !important; }

/* 语速 slider */
#speed-slider input[type=range] { accent-color: #2563EB !important; }
#speed-slider { margin: 0 !important; padding: 0 !important; }
#speed-col { padding-top: 0 !important; }

/* 所有滑块统一主题蓝（覆盖 Gradio 默认橙色） */
.gradio-container {
    --slider-color: #2563EB !important;
    --block-border-width: 0px !important;
}

input[type='range'] {
    accent-color: #2563EB !important;
}

input[type='range']::-webkit-slider-thumb {
    background: #2563EB !important;
    border: 2px solid #FFFFFF !important;
    box-shadow: 0 1px 3px rgba(26, 35, 53, 0.25) !important;
}

/* 左侧输入框紧凑 */
#left-panel textarea {
    padding: 6px 10px !important;
    min-height: unset !important;
    line-height: 1.5 !important;
}

/* 语气描述输入框固定高度，不拉伸 */
#instruct-text textarea {
    min-height: 70px !important;
    max-height: 100px !important;
    resize: none !important;
}

/* Accordion */
.gr-accordion {
    background: transparent !important;
    border: 1px solid #D0D5DD !important;
    border-radius: 8px !important;
    margin-top: 4px !important;
}

.gr-accordion > .label-wrap {
    padding: 10px 14px !important;
    color: #6B7A8D !important;
    font-size: 13px !important;
}

/* 音频上传组件 */
.gr-audio .wrap { background: #FFFFFF !important; border-color: #D0D5DD !important; }

/* 消息标签 */
#add-msg p { font-size: 12px !important; color: #7A8FA8 !important; margin: 4px 0 0 !important; }

/* 高级参数面板（右侧宽区卡片） */
#adv-panel {
    margin-top: 14px !important;
    border: 1px solid #E4E7EE !important;
    border-radius: 10px !important;
    background: #FFFFFF !important;
    padding: 4px 14px 10px !important;
}
#adv-panel .label-wrap, #adv-panel .label-wrap span {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #4A5A6D !important;
}
#adv-panel .gr-row, #adv-panel .row {
    gap: 18px !important;
    align-items: flex-start !important;
}
#adv-panel .label-container, #adv-panel label > span {
    font-size: 12px !important;
}
#adv-status p { font-size: 12px !important; color: #7A8FA8 !important; margin: 6px 0 0 !important; }
#adv-reset {
    max-width: 140px !important;
    height: 34px !important;
    margin-top: 22px !important;
}
"""


# ── 音频单例播放 + 暂停全停 ───────────────────────────────────
# Gradio 5.4 的 AudioPlayer 用 WaveSurfer 播放，内部 createElement("audio")，
# 且生成器流式更新时会对同一 waveform 重复 load()/play()（create_waveform 一次、
# 异步 load_audio 又一次），页面上会留下多个各自持有 <audio> 的实例。
# 曾经只劫持 play()（新播放前停掉上一个），但暂停按钮只作用于当前实例绑定的那个
# audio，遗留的仍在响 —— 表现为「界面显示已暂停、却还有声音」。
# 这里同时劫持 play/pause：
#   - play：任一 audio 开播前，停掉其它所有（保持同一时刻只有一个在播）；
#   - pause：任一 audio 被暂停时，停掉其它所有（暂停=全场静音，不留漏网之音）。
# WaveSurfer 创建的 <audio> 未必挂到 DOM，所以用闭包记住出现过的元素，而不是
# querySelectorAll 查 DOM。停别人一律走原生 origPause，避免触发被劫持的 pause
# 造成无限递归。用 head 注入而不改 site-packages，重装 Gradio 后依然生效。
AUDIO_SINGLETON_JS = """
<script>
(function () {
  var audios = [];
  var origPlay = HTMLMediaElement.prototype.play;
  var origPause = HTMLMediaElement.prototype.pause;

  function remember(a) {
    if (audios.indexOf(a) === -1) audios.push(a);
  }
  // 停掉除 except 外的所有 audio；用原生 pause，避免递归进入被劫持的 pause
  function stopOthers(except) {
    for (var i = 0; i < audios.length; i++) {
      var a = audios[i];
      if (a !== except && !a.paused) {
        try { origPause.call(a); } catch (e) {}
      }
    }
  }

  HTMLMediaElement.prototype.play = function () {
    remember(this);
    stopOthers(this);
    return origPlay.apply(this, arguments);
  };
  HTMLMediaElement.prototype.pause = function () {
    var ret = origPause.apply(this, arguments);
    stopOthers(this);
    return ret;
  };
})();
</script>
"""


# ── 语气预设 ──────────────────────────────────────────────────

INSTRUCT_PRESETS = {
    '默认': '',
    '轻松': '用轻松愉快的语气说话',
    '严肃': '用严肃认真的语气说话',
    '激励': '用激励热情的语气说话',
    '舒缓': '用舒缓平和的语气说话',
}


def on_preset_change(preset):
    val = INSTRUCT_PRESETS.get(preset, '')
    return gr.update(value=val, interactive=True)


# ── UI ────────────────────────────────────────────────────────

def build_ui():
    names = get_profile_names()
    default_profile = names[0] if names else None

    with gr.Blocks(css=CSS, head=AUDIO_SINGLETON_JS, title='语音合成') as demo:

        # 顶部标题栏
        with gr.Row(elem_id='app-header'):
            gr.Markdown('语音合成 · CosyVoice 3')

        # 主体三栏：左（清单）1 · 中（操作）2 · 右（结果）1.4
        with gr.Row(elem_id='main-row', equal_height=True):

            # ── 左列：模型 + 音色清单（会增长的内容，独立滚动）─────────
            with gr.Column(scale=1, elem_id='left-panel'):

                # 模型版本（多模型时显示，切换约需 1–2 分钟）
                if len(AVAILABLE_MODELS) > 1:
                    gr.Markdown('模型版本', elem_classes='cfg-label')
                    model_radio = gr.Radio(
                        choices=list(AVAILABLE_MODELS.keys()),
                        value=current_model_key,
                        label=None,
                        container=False,
                        elem_id='model-radio',
                    )
                    model_status = gr.Markdown('', elem_id='model-status')
                    gr.HTML('<div class="divider"></div>')

                # 音色清单
                with gr.Column(elem_id='profile-col'):
                    gr.Markdown('音色', elem_classes='cfg-label')
                    profile_radio = gr.Radio(
                        choices=names,
                        value=default_profile,
                        label=None,
                        container=False,
                        elem_id='profile-radio',
                    )
                    with gr.Row():
                        add_btn = gr.Button('+ 添加', size='sm', elem_id='add-btn')
                        del_btn = gr.Button('删除', size='sm', elem_id='del-btn')

                add_msg = gr.Markdown('', elem_id='add-msg')

                # 添加音色面板（默认隐藏）
                with gr.Group(visible=False, elem_id='add-panel') as add_panel:
                    new_name = gr.Textbox(
                        placeholder='音色名称',
                        label=None,
                        container=False,
                    )
                    new_audio = gr.Audio(
                        sources=['upload'],
                        type='filepath',
                        label='参考音频（WAV / M4A / MP3）',
                    )
                    new_ref = gr.Textbox(
                        placeholder='参考文本（与音频内容一致）',
                        label=None,
                        container=False,
                        lines=2,
                    )
                    with gr.Row():
                        save_btn = gr.Button('保存音色', elem_id='save-btn', scale=3)
                        cancel_btn = gr.Button('取消', elem_id='cancel-btn', scale=1)

            # ── 中列：输入操作区 ─────────────────────────────
            with gr.Column(scale=2, elem_id='center-panel'):

                with gr.Group(elem_id='input-group'):
                    tts_input = gr.Textbox(
                        placeholder='输入要合成的文本...',
                        label=None,
                        container=False,
                        lines=12,
                        elem_id='tts-input',
                    )

                    gen_btn = gr.Button('生成语音', elem_id='gen-btn')

            # ── 右列：合成结果（固定宽，始终可见）─────────────────
            with gr.Column(scale=1, elem_id='right-panel'):

                gr.Markdown('合成结果', elem_classes='cfg-label')
                status_msg = gr.Markdown('', elem_id='status-msg')
                audio_out = gr.Audio(
                    label=None,
                    type='filepath',
                    autoplay=True,
                    container=True,
                    elem_id='audio-out',
                )

                gr.Markdown('合成日志', elem_classes='cfg-label')
                log_box = gr.Textbox(
                    value='',
                    label=None,
                    container=False,
                    lines=6,
                    max_lines=12,
                    interactive=False,
                    elem_id='log-box',
                    placeholder='合成日志将在此显示...',
                    autoscroll=True,
                )

                # 运行日志：进程级 stdout/stderr（模型加载、报错、依赖警告都在这里）。
                # 和上面的「合成日志」是两回事——那个讲这次合成了什么，这个讲进程怎么了。
                # 默认收起、手动刷新，不做轮询：日志一刷整页跟着重排，反而看不清。
                with gr.Accordion('运行日志（启动 / 报错）', open=False,
                                  elem_id='proc-log-panel'):
                    proc_log_box = gr.Textbox(
                        value='',
                        label=None,
                        container=False,
                        lines=8,
                        max_lines=16,
                        interactive=False,
                        elem_id='proc-log-box',
                        placeholder='页面打开时读取；要最新内容点「刷新」',
                        autoscroll=True,
                    )
                    proc_log_refresh = gr.Button('刷新', size='sm', elem_id='proc-log-refresh')

                # 语速
                with gr.Column(elem_id='speed-col'):
                    gr.Markdown('语速', elem_classes='cfg-label')
                    speed = gr.Slider(
                        minimum=0.5, maximum=2.0,
                        value=config.get('speed', 1.0),
                        step=0.05,
                        label=None,
                        container=False,
                        elem_id='speed-slider',
                    )

                gr.HTML('<div class="divider"></div>')

                gr.Markdown('语气描述', elem_classes='cfg-label')
                instruct_text = gr.Textbox(
                    value='',
                    placeholder='如：用温柔的语气说话（保持简短）',
                    label=None,
                    container=False,
                    lines=3,
                    interactive=True,
                    elem_id='instruct-text',
                )
                instruct_preset = gr.Radio(
                    choices=list(INSTRUCT_PRESETS.keys()),
                    value='默认',
                    label=None,
                    container=False,
                    elem_id='instruct-preset',
                )

                # ── 高级参数（右列卡片，滑块两行排布）──────────
                _adv = dict(ADV_DEFAULTS)
                _adv.update(config.get('advanced') or {})
                with gr.Accordion('高级参数（即时生效，无需重启）', open=False, elem_id='adv-panel'):
                    with gr.Row(equal_height=True):
                        adv_cfg = gr.Slider(
                            minimum=0.3, maximum=1.0, step=0.01,
                            value=float(_adv['cfg_rate']),
                            label='音色贴合度 CFG',
                            info='↑ 更贴参考音色但更生硬，↓ 更自然',
                            scale=1,
                        )
                        adv_top_p = gr.Slider(
                            minimum=0.5, maximum=1.0, step=0.01,
                            value=float(_adv['top_p']),
                            label='采样 top_p',
                            info='↑ 更鲜活多变，↓ 更稳定平淡',
                            scale=1,
                        )
                    with gr.Row(equal_height=True):
                        adv_top_k = gr.Slider(
                            minimum=5, maximum=50, step=1,
                            value=int(_adv['top_k']),
                            label='采样 top_k',
                            info='候选 token 数上限',
                            scale=1,
                        )
                        adv_tau = gr.Slider(
                            minimum=0.0, maximum=0.3, step=0.01,
                            value=float(_adv['tau_r']),
                            label='重复抑制 tau_r',
                            info='↑ 减少结巴 / 重复词',
                            scale=1,
                        )
                    with gr.Row(equal_height=True):
                        adv_steps = gr.Slider(
                            minimum=5, maximum=30, step=1,
                            value=int(_adv['n_timesteps']),
                            label='flow 步数',
                            info='↑ 音质更好，速度更慢',
                            scale=1,
                        )
                        adv_hop_min = gr.Slider(
                            minimum=20, maximum=200, step=10,
                            value=int(_adv['hop_min']),
                            label='分块最小 (token)',
                            info='越小越流畅、接缝越多',
                            scale=1,
                        )
                        adv_hop_max = gr.Slider(
                            minimum=40, maximum=300, step=10,
                            value=int(_adv['hop_max']),
                            label='分块最大 (token)',
                            info='越大越连贯、延迟越高',
                            scale=1,
                        )
                    with gr.Row(equal_height=True):
                        adv_stream = gr.Checkbox(
                            value=bool(_adv['stream']),
                            label='流式合成（关闭更连贯，延迟更高）',
                            scale=2,
                        )
                        adv_reset = gr.Button('恢复默认参数', size='sm', elem_id='adv-reset', scale=1)
                    adv_status = gr.Markdown('', elem_id='adv-status')

        # ── 事件绑定 ──────────────────────────────────────────

        def open_add_panel():
            return (
                gr.update(visible=True),
                gr.update(value=''),
                gr.update(value=None),
                gr.update(value=''),
            )

        # 模型切换（卸载旧模型 + 加载新模型，约 1–2 分钟，流式反馈进度）
        if len(AVAILABLE_MODELS) > 1:
            def switch_model(key):
                if key == current_model_key:
                    yield f'当前已是 {key}'
                    return
                yield f'⏳ 正在切换到 {key}（卸载旧模型 + 加载新模型，约 1–2 分钟）...'
                try:
                    load_model(key)
                except Exception as e:
                    yield f'❌ 切换失败：{e}'
                    return
                yield f'✅ 已切换到 {key}'

            model_radio.change(
                fn=switch_model,
                inputs=[model_radio],
                outputs=[model_status],
            )

        add_btn.click(
            fn=open_add_panel,
            outputs=[add_panel, new_name, new_audio, new_ref],
        )

        save_btn.click(
            fn=add_profile,
            inputs=[new_name, new_audio, new_ref],
            outputs=[profile_radio, add_panel, add_msg],
        )

        del_btn.click(
            fn=delete_profile,
            inputs=[profile_radio],
            outputs=[profile_radio, add_msg],
        )

        cancel_btn.click(
            fn=lambda: gr.update(visible=False),
            outputs=[add_panel],
        )

        instruct_preset.change(
            fn=on_preset_change,
            inputs=[instruct_preset],
            outputs=[instruct_text],
        )

        # 高级参数：滑块松手即应用并持久化；勾选框改变即生效
        adv_inputs = [adv_cfg, adv_top_p, adv_top_k, adv_tau, adv_steps,
                      adv_hop_min, adv_hop_max, adv_stream]
        for _comp in (adv_cfg, adv_top_p, adv_top_k, adv_tau, adv_steps, adv_hop_min, adv_hop_max):
            _comp.release(fn=apply_advanced_ui, inputs=adv_inputs, outputs=[adv_status])
        adv_stream.change(fn=apply_advanced_ui, inputs=adv_inputs, outputs=[adv_status])
        adv_reset.click(
            fn=reset_advanced_ui,
            outputs=[adv_cfg, adv_top_p, adv_top_k, adv_tau, adv_steps,
                     adv_hop_min, adv_hop_max, adv_stream, adv_status],
        )

        # 点「生成语音」立即置灰禁用，避免生成期间重复点击叠加出多个音频；
        # 生成结束（成功/失败/异常，.then 无论成败都触发）统一恢复按钮。
        gen_btn.click(
            fn=lambda: gr.update(interactive=False),
            inputs=[],
            outputs=[gen_btn],
        ).then(
            fn=generate,
            inputs=[tts_input, profile_radio, speed, instruct_preset, instruct_text],
            outputs=[audio_out, status_msg, log_box],
        ).then(
            fn=lambda: gr.update(interactive=True),
            inputs=[],
            outputs=[gen_btn],
        )

        def on_page_load():
            """每次页面刷新时从配置文件重新加载音色列表"""
            global config
            config = load_config()
            names = get_profile_names()
            val = names[0] if names else None
            return gr.update(choices=names, value=val)

        demo.load(fn=on_page_load, outputs=[profile_radio])

        # 运行日志：页面打开读一次、点「刷新」再读一次——全程不轮询
        # （gradio 5 的 Accordion 没有 expand 事件，展开不会触发回调，所以靠页面加载 + 手动刷新）
        proc_log_refresh.click(fn=read_process_log, outputs=[proc_log_box])
        demo.load(fn=read_process_log, outputs=[proc_log_box])

    return demo


# ── JSON API（供外部程序调用）─────────────────────────────────
from fastapi import Request as _FRequest
from fastapi.responses import JSONResponse as _JSONResponse

# build_ui() 返回后 demo 还不存在，所以 API 挂载放在 build_ui() 内部之后的模块级执行
# 用懒加载方式：通过 @demo.app 在模块最后统一注册

def _register_api(app):
    @app.get('/api/profiles')
    async def _api_profiles():
        """返回已保存的音色列表"""
        _cfg = load_config()
        return _JSONResponse({'profiles': [p['name'] for p in _cfg.get('profiles', [])]})

    @app.get('/api/advanced')
    async def _api_advanced():
        """返回当前高级推理参数"""
        _cfg = load_config()
        adv = dict(ADV_DEFAULTS)
        adv.update(_cfg.get('advanced') or {})
        return _JSONResponse({'advanced': adv})

    @app.get('/api/models')
    async def _api_models():
        """返回可用模型列表与当前加载的模型"""
        return _JSONResponse({
            'models': list(AVAILABLE_MODELS.keys()),
            'current': current_model_key,
        })

    @app.post('/api/synthesize')
    async def _api_synthesize(request: _FRequest):
        """
        输入：{ "text": "...", "profile_name": "...", "speed": 1.0, "instruct_text": "",
                "model": "CosyVoice 3",                                  # 可选，切换模型
                "advanced": { "cfg_rate": 0.7, "top_p": 0.8, "n_timesteps": 10 } }   # advanced 可选
        输出：{ "audio_path": "/Users/<you>/Desktop/CosyVoice_20261217_095015_ab12cd.wav", "status": "生成完成" }
        """
        try:
            data = await request.json()
        except Exception:
            return _JSONResponse({'error': 'invalid JSON'}, status_code=400)

        text         = (data.get('text') or '').strip()
        profile_name = (data.get('profile_name') or '').strip()
        speed        = float(data.get('speed') or 1.0)
        instruct     = (data.get('instruct_text') or '').strip()

        if not text:
            return _JSONResponse({'error': 'text is required'}, status_code=400)
        if not profile_name:
            return _JSONResponse({'error': 'profile_name is required'}, status_code=400)

        # 可选：按需切换模型（同步阻塞，首次切换约 1–2 分钟）
        model_req = (data.get('model') or '').strip()
        if model_req and model_req != current_model_key:
            match = next((k for k in AVAILABLE_MODELS
                          if model_req in k or model_req in AVAILABLE_MODELS[k]), None)
            if match is None:
                return _JSONResponse(
                    {'error': f'unknown model: {model_req}', 'models': list(AVAILABLE_MODELS.keys())},
                    status_code=400)
            try:
                load_model(match)
            except Exception as e:
                return _JSONResponse({'error': f'model switch failed: {e}'}, status_code=500)

        # 可选：单次请求覆盖高级参数（仅进程内生效，不写配置文件）
        adv_override = data.get('advanced')
        if isinstance(adv_override, dict):
            adv = dict(config.get('advanced') or ADV_DEFAULTS)
            adv.update({k: v for k, v in adv_override.items() if k in ADV_DEFAULTS})
            config['advanced'] = adv

        audio_path, status = _generate_sync(text, profile_name, speed, '默认', instruct)
        if audio_path is None:
            return _JSONResponse({'error': status}, status_code=500)

        return _JSONResponse({'audio_path': audio_path, 'status': status})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--model', type=str, default=None,
                        help='初始模型：pretrained_models 下的 CosyVoice 3 目录名（默认自动选择）')
    parser.add_argument('--model_dir', type=str, default=None,
                        help='直接指定模型目录（优先于 --model）')
    args = parser.parse_args()

    if args.model_dir:
        init_key = next((k for k, v in AVAILABLE_MODELS.items()
                         if os.path.realpath(v) == os.path.realpath(args.model_dir)), None)
        if init_key is None:
            AVAILABLE_MODELS[f'自定义 · {os.path.basename(args.model_dir)}'] = args.model_dir
            init_key = list(AVAILABLE_MODELS.keys())[-1]
    elif args.model:
        init_key = next((k for k in AVAILABLE_MODELS
                         if args.model in k or args.model in AVAILABLE_MODELS[k]), None)
        if init_key is None:
            print(f'警告：未找到匹配 "--model {args.model}" 的模型，回退到默认')
    else:
        init_key = None
    if init_key is None:
        # 默认优先 CosyVoice 3，其次第一个可用模型
        init_key = next((k for k in AVAILABLE_MODELS if 'CosyVoice 3' in k),
                        next(iter(AVAILABLE_MODELS), None))
    if init_key is None:
        raise SystemExit('pretrained_models 下没有可用模型，请先下载权重')

    # 命令行直跑时把 stdout/stderr 接进日志文件——必须在 load_model 之前，
    # 否则模型加载那几十秒的输出（最需要看的部分）留不下来。
    install_log_tee()

    print(f'加载模型: {init_key} → {AVAILABLE_MODELS[init_key]}')
    load_model(init_key)
    config = load_config()

    demo = build_ui()
    demo.queue(max_size=4)
    # 注意：launch() 会重新创建 FastAPI app（blocks.py: self.app = App.create_app），
    # 自定义路由必须在 launch 之后注册，否则全部 404
    demo.launch(server_name='0.0.0.0', server_port=args.port, prevent_thread_lock=True)
    _register_api(demo.app)
    demo.block_thread()
