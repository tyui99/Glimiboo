"""Node-level compatibility shims shared by the server and the test clients.

Both are consequences of this container's packaging, not of the model:

1. There is no system `ffmpeg`/`ffprobe`. `imageio-ffmpeg` ships an ffmpeg binary, so we
   put it on PATH for the pieces of minicpmo/moviepy that shell out.
2. `torchaudio` 2.10 in the vendor stack routes `load()` through `torchcodec`, which is
   not available for DTK. Reading with `soundfile` gives the same float32/sample-rate
   contract for the wav assets we use, so we bind that instead of installing another
   binary dependency.

Import this module before anything that may load audio.
"""
from __future__ import annotations

import os

_SHIMS_APPLIED = False


def apply() -> None:
    global _SHIMS_APPLIED
    if _SHIMS_APPLIED:
        return

    import imageio_ffmpeg

    ff_dir = os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())
    if ff_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = ff_dir + os.pathsep + os.environ.get("PATH", "")

    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    def _load(path, *args, **kwargs):
        data, sr = sf.read(str(path), always_2d=True)
        return torch.from_numpy(np.ascontiguousarray(data.T)).float(), sr

    torchaudio.load = _load
    _SHIMS_APPLIED = True
