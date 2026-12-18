import hashlib
import json

import librosa
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from math import gcd


class LogMel:
    def __init__(self, folder, config):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.rate = config["sample_rate"]
        self.n_fft = config["n_fft"]
        self.hop = config["hop_length"]
        self.window = np.hanning(self.n_fft + 1)[:-1].astype(np.float32)
        self.filters = librosa.filters.mel(sr=self.rate, n_fft=self.n_fft, n_mels=config["mel_bins"])
        self.fingerprint = json.dumps(config, sort_keys=True)

    def __call__(self, audio_path):
        stat = audio_path.stat()
        key = f"{audio_path}:{stat.st_size}:{stat.st_mtime_ns}:{self.fingerprint}"
        name = hashlib.sha256(key.encode()).hexdigest()
        cache = self.folder / f"{name}.npy"
        if cache.is_file():
            return np.load(cache)
        wave, rate = sf.read(audio_path, dtype="float32", always_2d=True)
        if len(wave) == 0:
            raise ValueError(f"Empty audio: {audio_path}")
        mono = wave.mean(axis=1)
        if rate != self.rate:
            divisor = gcd(rate, self.rate)
            mono = resample_poly(mono, self.rate // divisor, rate // divisor)
        stft = librosa.stft(mono, n_fft=self.n_fft, hop_length=self.hop, window=self.window)
        power = np.abs(stft) ** 2
        logmel = (np.log(np.maximum(self.filters @ power, 1e-8)) + 9) / 5
        logmel = logmel.astype(np.float32)
        temp = cache.with_suffix(".partial.npy")
        np.save(temp, logmel)
        temp.replace(cache)
        return logmel
