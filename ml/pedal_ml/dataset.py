import torch
import soundfile as sf
from torch.utils.data import Dataset


def read_audio_pair(dry_path, wet_path):
    dry, dry_rate = sf.read(dry_path, dtype="float32")
    wet, wet_rate = sf.read(wet_path, dtype="float32")

    if dry_rate != wet_rate:
        raise ValueError("Dry and wet sample rates must match")

    if dry.shape != wet.shape:
        raise ValueError("Dry and wet audio shapes must match")

    if dry.ndim != 1:
        raise ValueError("This first version expects mono audio")

    return dry, wet, dry_rate


class PairedAudioDataset(Dataset):
    def __init__(self, dry_path, wet_path, chunk_size=4096):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        dry, wet, rate = read_audio_pair(dry_path, wet_path)
        if len(dry) < chunk_size:
            raise ValueError("Recording is shorter than one chunk")

        self.sample_rate = rate
        self.chunk_size = chunk_size

        # Shape: [channels, samples], with one channel.
        self.dry = torch.from_numpy(dry).unsqueeze(0)
        self.wet = torch.from_numpy(wet).unsqueeze(0)

    def __len__(self):
        return self.dry.shape[1] // self.chunk_size

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)

        start = index * self.chunk_size
        end = start + self.chunk_size

        return self.dry[:, start:end], self.wet[:, start:end]
