"""Kim Mel-Band RoFormer 를 PyTorch 로 불러 한 조각(8 초) 돌려 본다 — 체크포인트 · 띠 계산(librosa 대역) 확인."""
import sys, time, yaml
from pathlib import Path
import torch
W = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(W / "pydeps"), str(W / "src")]
from models.mel_band_roformer.mel_band_roformer import MelBandRoformer

def load():
    cfg = yaml.load(open(W / "src/configs/config_vocals_mel_band_roformer.yaml"), Loader=yaml.FullLoader)
    m = cfg["model"]; m["flash_attn"] = False
    model = MelBandRoformer(**m)
    sd = torch.load(W / "work/MelBandRoformer.ckpt", map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.eval(), cfg

if __name__ == "__main__":
    model, cfg = load()
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M")
    x = torch.randn(1, 2, 352800) * 0.1
    with torch.no_grad():
        t = time.time(); y = model(x); print("cpu eager", y.shape, round(time.time() - t, 2), "s")
