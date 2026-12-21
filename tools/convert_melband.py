"""Kim Mel-Band RoFormer(보컬) → Core ML, STFT / iSTFT 는 빼고.

    앱(vDSP)  : 섞인 소리 ── STFT(n_fft 2048, hop 441, Hann, center·reflect) ──> spec [1, 2050, 801, 2]
                (주파수×채널: f0L f0R f1L f1R … , 마지막 축 실수·허수)
    Core ML   : spec ──> 보컬 spec [1, 2050, 801, 2]  (띠 나누기 · 축 주의 · 마스크 · 겹친 띠 평균 · 복소 곱)
    앱(vDSP)  : 보컬 spec ── iSTFT ──> 보컬, 반주 = 섞인 소리 − 보컬

scatter_add(겹친 띠의 마스크 평균)는 상수 행렬 곱으로, 복소수는 실수 · 허수 두 칸으로 바꾼다.

    python tools/convert_melband.py --precision float16 --out work/MelBandRoformer.mlpackage --check
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import coremltools as ct
W = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(W / "pydeps"), str(W / "src"), str(W / "tools")]
from load_ref import load
from einops import rearrange, pack, unpack

import coremltools.converters.mil.frontend.torch.ops as ct_torch_ops
from coremltools.converters.mil import Builder as mb

def patch_coremltools_scalar_cast():
    """coremltools 9 + NumPy 2: 한 칸짜리 배열을 int() 로 바꾸다 실패한다 — .item() 으로(PineAIDemucsModel 과 같은 고침)."""
    orig = ct_torch_ops._cast
    def cast(context, node, dtype, dtype_name):
        x = ct_torch_ops._get_inputs(context, node, expected=1)[0]
        if x.can_be_folded_to_const() and isinstance(x.val, np.ndarray) and x.val.size == 1:
            context.add(mb.const(val=dtype(x.val.item()), name=node.name), node.name); return
        orig(context, node, dtype, dtype_name)
    ct_torch_ops._cast = cast
patch_coremltools_scalar_cast()

T = 801            # 8 초(352800) 의 STFT 프레임 수
F2 = 2050          # 1025 주파수 × 2 채널

class Core(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        idx = m.freq_indices.long()                      # [K] — 띠마다 이어 붙인 (f s) 자리
        K = idx.numel()
        A = torch.zeros(F2, K)
        A[idx, torch.arange(K)] = 1.0
        denom = m.num_bands_per_freq.float().repeat_interleave(2).clamp(min=1e-8)   # (f r) 순서, r=2
        self.register_buffer("idx", idx)
        self.register_buffer("avg", A / denom[:, None])  # 겹친 띠 평균까지 한 번에
    def forward(self, spec):                             # spec [1, F2, T, 2]
        m = self.m
        x = spec[:, self.idx]                            # [1, K, T, 2]
        x = rearrange(x, 'b f t c -> b t (f c)')
        x = m.band_split(x)
        for time_transformer, freq_transformer in m.layers:
            x = rearrange(x, 'b t f d -> b f t d'); x, ps = pack([x], '* t d')
            x = time_transformer(x); x, = unpack(x, ps, '* t d')
            x = rearrange(x, 'b f t d -> b t f d'); x, ps = pack([x], '* f d')
            x = freq_transformer(x); x, = unpack(x, ps, '* f d')
        mask = m.mask_estimators[0](x)                   # [1, T, K*2]
        mask = rearrange(mask, 'b t (f c) -> b c f t', c=2)   # [1, 2, K, T]
        mr = torch.matmul(self.avg, mask[0, 0])          # [F2, T]
        mi = torch.matmul(self.avg, mask[0, 1])
        sr, si = spec[0, :, :, 0], spec[0, :, :, 1]
        out = torch.stack([sr * mr - si * mi, sr * mi + si * mr], dim=-1)
        return out[None]                                 # [1, F2, T, 2]

def stft(m, audio):                                      # audio [2, N] → [1, F2, T, 2]
    win = torch.hann_window(2048)
    s = torch.stft(audio, n_fft=2048, hop_length=441, win_length=2048, window=win, normalized=False,
                   center=True, pad_mode="reflect", return_complex=True)        # [2, 1025, T]
    s = torch.view_as_real(s)                            # [2, 1025, T, 2]
    return rearrange(s, 's f t c -> 1 (f s) t c')

def istft(spec, length):                                 # [1, F2, T, 2] → [2, N]
    s = rearrange(spec[0], '(f s) t c -> s f t c', s=2)
    s = torch.view_as_complex(s.contiguous())
    return torch.istft(s, n_fft=2048, hop_length=441, win_length=2048, window=torch.hann_window(2048), length=length)

def snr(ref, est):
    ref = np.asarray(ref, np.float64); est = np.asarray(est, np.float64)
    return 10 * np.log10((ref ** 2).sum() / max(((ref - est) ** 2).sum(), 1e-20))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["float16", "float32"], default="float16")
    ap.add_argument("--out", default=str(W / "work/MelBandRoformer.mlpackage"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--audio", help="검사용 스테레오 WAV/FLAC(44.1kHz) — 없으면 잡음")
    a = ap.parse_args()
    model, _ = load()
    core = Core(model).eval()
    if a.audio:
        import soundfile as sf
        y, sr = sf.read(a.audio, dtype="float32", always_2d=True); assert sr == 44100
        start = min(len(y) // 3, max(0, len(y) - 352800))
        audio = torch.from_numpy(y[start:start + 352800].T.copy())
    else:
        torch.manual_seed(0); audio = torch.randn(2, 352800) * 0.1
    spec = stft(model, audio)
    with torch.no_grad():
        ref = model(audio[None])[0]                      # 원래 모델(STFT 포함)
        mine = istft(core(spec), 352800)
    print(f"split torch vs original: {snr(ref.numpy(), mine.numpy()):.1f} dB")
    if Path(a.out).exists() and not a.check:
        pass
    t = time.time()
    with torch.no_grad():
        traced = torch.jit.trace(core, spec)
    print(f"traced in {time.time() - t:.0f} s")
    t = time.time()
    mlm = ct.convert(traced, inputs=[ct.TensorType(name="spec", shape=spec.shape)], outputs=[ct.TensorType(name="vocals")],
                     minimum_deployment_target=ct.target.macOS13,
                     compute_precision=ct.precision.FLOAT16 if a.precision == "float16" else ct.precision.FLOAT32)
    print(f"converted in {time.time() - t:.0f} s")
    mlm.short_description = "Mel-Band RoFormer vocals (Kimberley Jensen, MIT) — body without STFT/iSTFT"
    mlm.save(a.out); print("saved", a.out)
    if a.check:
        for cu in (ct.ComputeUnit.CPU_AND_GPU, ct.ComputeUnit.CPU_AND_NE):
            mm = ct.models.MLModel(a.out, compute_units=cu)
            x = {"spec": spec.numpy()}
            mm.predict(x)
            t = time.time(); o = mm.predict(x)["vocals"]; dt = time.time() - t
            v = istft(torch.from_numpy(o.astype(np.float32)), 352800).numpy()
            print(f"{cu.name}: {dt:.2f} s / 8 s chunk, vs original {snr(ref.numpy(), v):.1f} dB, finite={np.isfinite(o).all()}")
