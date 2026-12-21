Pine Player Pro — AI vocal / instrumental separation model (Mel-Band RoFormer)

MelBandRoformer.mlmodelc
  Core ML model (ML Program, float16, macOS 13+, Apple silicon).
  Converted from Kimberley Jensen's Mel-Band RoFormer vocal model
  (MelBandRoformer.ckpt, 228 M parameters) without its STFT/iSTFT.
  Input  "spec"   [1, 2050, 801, 2]: STFT of 8 s of 44.1 kHz stereo audio
         (n_fft 2048, hop 441, periodic Hann, centered with reflect padding,
         not normalized), frequency x channel interleaved, real/imag last.
  Output "vocals" [1, 2050, 801, 2]: the vocal spectrum in the same layout.
  The app computes the STFT/iSTFT; instrumental = mix - vocals.
  Run it on CPU and GPU (MLComputeUnitsCPUAndGPU). Matches the PyTorch model
  to 69 dB SNR. About 1.5 s per 8 s window on M2.

Install
  Pine Player Pro downloads and installs this automatically (in a version that
  supports it).
  Manual install: unzip and place MelBandRoformer.mlmodelc in
  ~/Music/PinePlayerPro/Models/

License
  Weights: MIT (Kimberley Jensen). Architecture code: MIT (Phil Wang).
  See LICENSE-melbandroformer.txt.
