"""用 campplus 说话人嵌入测量：旧转换路径把参考音色拉离原声多远。"""
import numpy as np
import onnxruntime
import torch
import torchaudio.compliance.kaldi as kaldi
from cosyvoice.utils.file_utils import load_wav

so = onnxruntime.SessionOptions()
so.intra_op_num_threads = 1
sess = onnxruntime.InferenceSession('pretrained_models/Fun-CosyVoice3-0.5B/campplus.onnx',
                                    sess_options=so, providers=['CPUExecutionProvider'])


def embed(path):
    wav = load_wav(path, 16000)
    feat = kaldi.fbank(wav, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    out = sess.run(None, {sess.get_inputs()[0].name: feat.unsqueeze(0).numpy()})[0].flatten()
    return out / np.linalg.norm(out)


origin = embed('asset/zero_shot_prompt.wav')
old = embed('/tmp/ref_old.wav')
plain16 = embed('/tmp/ref_plain16k.wav')
new = embed('/tmp/ref_new.wav')
print('原始 wav  vs 旧路径(16k+EQ+压缩) 余弦相似度: %.4f' % float(origin @ old))
print('原始 wav  vs 新路径(24k 原样)    余弦相似度: %.4f' % float(origin @ new))
print('原始      vs 纯 16k(不做EQ)      余弦相似度: %.4f' % float(origin @ plain16))
print('旧路径    vs 新路径              余弦相似度: %.4f' % float(old @ new))
