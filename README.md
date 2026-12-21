# PineAIMelRoformer

[English](#english) · [한국어](#한국어)

---

## English

Core ML model and distribution files for **high-quality vocal / instrumental separation** in Pine Player Pro's AI waveform editor.

The model is Kimberley Jensen's [Mel-Band RoFormer vocal model](https://huggingface.co/KimberleyJSN/melbandroformer) (MIT), converted to Core ML without its STFT/iSTFT. It outputs the vocals; the app computes the instrumental as *mix − vocals*.

> Large files (`*.zip`, `weights/*.bin`) are stored with [Git LFS](https://git-lfs.com).

### Folder structure

```
PineAIMelRoformer/
├── upload/                        # Files uploaded to the GitHub release
│   ├── models.json                # Manifest the app reads to download and install
│   └── MelBandRoformer-1.0.zip    # Distribution package (zipped contents of work/)
├── work/
│   ├── MelBandRoformer.mlmodelc/  # Compiled Core ML model
│   ├── LICENSE-melbandroformer.txt
│   └── README.txt
└── tools/
    ├── convert_melband.py         # PyTorch → Core ML converter and accuracy check
    ├── load_ref.py                # Loads the checkpoint into the reference model
    └── librosa_shim/              # librosa.filters.mel only (band layout), no numba
```

### Model details

| Item | Value |
| --- | --- |
| File | `MelBandRoformer.mlmodelc` (452 MB) |
| Format | Core ML ML Program (spec v7), Float16, macOS 13+ |
| Origin | `MelBandRoformer.ckpt`, 228 M parameters, config `config_vocals_mel_band_roformer.yaml` |
| Input | `spec` [1, 2050, 801, 2] — STFT of 8 s (352 800 samples, 44.1 kHz stereo): n_fft 2048, hop 441, periodic Hann, centered (reflect), not normalized. Axis 1 is frequency × channel (f0L f0R f1L …), last axis real/imag |
| Output | `vocals` [1, 2050, 801, 2] — same layout |
| Accuracy | 69 dB SNR against the PyTorch model (one 8 s window of a real song, GPU) |
| Speed | ~1.5 s per 8 s window on M2 (GPU); Neural Engine is slower (5.6 s) |
| Compute units | CPU and GPU |

The band split's overlapping-band mask average (`scatter_add` in PyTorch) is converted to a constant matrix product, and complex numbers to real/imag pairs, so the graph has no complex tensors.

### Convert

```
python tools/convert_melband.py --precision float16 --out work/MelBandRoformer.mlpackage --check --audio <44.1kHz stereo wav>
xcrun coremlcompiler compile work/MelBandRoformer.mlpackage <out>
```
Needs torch, coremltools 9, einops, `beartype==0.14.1`, `rotary_embedding_torch==0.3.5`, the [reference code](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model) as `src/`, and the checkpoint in `work/`.

### License

Converter scripts: MIT (this repository). Model weights: MIT (Kimberley Jensen). Architecture code: MIT (Phil Wang, lucidrains/BS-RoFormer). See `work/LICENSE-melbandroformer.txt`.

---

## 한국어

Pine Player Pro 의 AI 파형 편집기에서 쓰는 **고품질 보컬 · 반주 분리** Core ML 모델과 배포 파일입니다.

Kimberley Jensen 의 [Mel-Band RoFormer 보컬 모델](https://huggingface.co/KimberleyJSN/melbandroformer)(MIT)을 STFT/iSTFT 를 뺀 채 Core ML 로 바꾼 것입니다. 모델은 보컬을 내고, 앱이 반주를 *섞인 소리 − 보컬* 로 계산합니다.

- 입력 `spec` [1, 2050, 801, 2]: 8 초(44.1 kHz 스테레오)의 STFT(n_fft 2048, hop 441, 주기 Hann, center · reflect, 정규화 없음). 둘째 축은 주파수 × 채널, 마지막 축은 실수 · 허수.
- 출력 `vocals`: 같은 배치의 보컬 스펙트럼.
- PyTorch 원래 모델과 69 dB 일치, M2 GPU 에서 8 초 창 하나에 약 1.5 초.
- 라이선스: 변환 스크립트 MIT, 가중치 MIT(Kimberley Jensen), 구조 코드 MIT(Phil Wang).
