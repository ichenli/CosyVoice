"""对比参考音频两条转换路径对音色的影响：旧（16k+EQ+压缩）vs 新（24k 原样）。"""
import subprocess
import numpy as np
import torch
import torchaudio

SRC = '/tmp/ref_test.m4a'
OLD_FILTER = ('equalizer=f=200:width_type=o:w=2:g=2,'
              'acompressor=threshold=-18dB:ratio=2.5:attack=5:release=50')


def ffmpeg_out(path, sr, af=None):
    cmd = ['ffmpeg', '-y', '-i', SRC, '-ar', str(sr), '-ac', '1']
    if af:
        cmd += ['-af', af]
    cmd += ['-c:a', 'pcm_s16le', path]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


def metrics(path, eval_sr=24000):
    wav, sr = torchaudio.load(path)
    wav = wav.mean(0, keepdim=True)
    if sr != eval_sr:
        wav = torchaudio.functional.resample(wav, sr, eval_sr)
    x = wav.squeeze(0).numpy()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freq = np.fft.rfftfreq(len(x), 1 / eval_sr)
    energy = spec ** 2
    total = energy.sum() + 1e-12
    centroid = float((freq * energy).sum() / total)
    low = float(energy[freq < 300].sum() / total * 100)
    mid = float(energy[(freq >= 300) & (freq < 3000)].sum() / total * 100)
    high = float(energy[freq >= 8000].sum() / total * 100)
    rms = float(np.sqrt((x ** 2).mean()))
    peak = float(np.abs(x).max())
    return dict(sr=sr, centroid=centroid, low=low, mid=mid, high=high,
                rms=rms, peak=peak, crest=peak / (rms + 1e-9))


ffmpeg_out('/tmp/ref_old.wav', 16000, OLD_FILTER)
ffmpeg_out('/tmp/ref_new.wav', 24000, None)

print(f"{'指标':<14}{'旧路径 16k+EQ':>16}{'新路径 24k 原样':>18}")
mo, mn = metrics('/tmp/ref_old.wav'), metrics('/tmp/ref_new.wav')
rows = [
    ('频谱质心 Hz', 'centroid', '%.0f'),
    ('<300Hz 能量 %', 'low', '%.1f'),
    ('8kHz 以上能量 %', 'high', '%.2f'),
    ('RMS', 'rms', '%.4f'),
    ('峰值/RMS（动态）', 'crest', '%.2f'),
]
for label, key, fmt in rows:
    print(f'{label:<14}{fmt % mo[key]:>16}{fmt % mn[key]:>18}')
