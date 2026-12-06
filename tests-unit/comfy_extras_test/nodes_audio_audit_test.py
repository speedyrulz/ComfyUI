import hashlib
import wave

import av
import numpy as np
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import folder_paths  # noqa: E402
from comfy_extras import nodes_audio  # noqa: E402


def test_x5_load_unsigned_8bit_wav(tmp_path):
    path = str(tmp_path / "u8.wav")
    raw = bytes([0, 64, 128, 192, 255])
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(raw)
    wav, sr = nodes_audio.load(path)
    assert wav.dtype == torch.float32 and sr == 8000
    assert torch.equal(wav[0], (torch.tensor(list(raw), dtype=torch.float32) - 128) / 128)


def test_x5_load_float64_wav_returns_float32(tmp_path):
    path = str(tmp_path / "f64.wav")
    data = np.random.rand(1, 800)
    with av.open(path, "w") as c:
        s = c.add_stream("pcm_f64le", rate=8000, layout="mono")
        frame = av.AudioFrame.from_ndarray(data, format="dbl", layout="mono")
        frame.sample_rate = 8000
        for pk in s.encode(frame):
            c.mux(pk)
        for pk in s.encode(None):
            c.mux(pk)
    wav, _ = nodes_audio.load(path)
    assert wav.dtype == torch.float32


def test_x6_fingerprint_hashes_file_in_chunks(tmp_path, monkeypatch):
    data = bytes(range(256)) * 20000
    (tmp_path / "a.wav").write_bytes(data)
    monkeypatch.setattr(folder_paths, "input_directory", str(tmp_path))

    real_open = open
    sizes = []

    class Recorder:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

        def read(self, n=-1):
            sizes.append(n)
            return self.f.read(n)

    monkeypatch.setattr(nodes_audio, "open", lambda p, m="r": Recorder(real_open(p, m)), raising=False)
    assert nodes_audio.LoadAudio.fingerprint_inputs("a.wav") == hashlib.sha256(data).hexdigest()
    assert -1 not in sizes and len(sizes) > 1
