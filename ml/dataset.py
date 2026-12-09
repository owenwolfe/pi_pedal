from pedal_ml.dataset import PairedAudioDataset


__all__ = ["PairedAudioDataset"]


# quick check with the distortion pair
if __name__ == "__main__":
    from torch.utils.data import DataLoader

    from pedal_ml.distortion.paths import TRAIN_DRY, TRAIN_WET

    dataset = PairedAudioDataset(TRAIN_DRY, TRAIN_WET, chunk_size=4096)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    dry_batch, wet_batch = next(iter(loader))
    dry, wet = dataset[0]

    print("Dry batch:", dry_batch.shape)
    print("Wet batch:", wet_batch.shape)
    print("Chunks:", len(dataset))
    print("Sample rate:", dataset.sample_rate)
    print("Dry:", dry.shape)
    print("Wet:", wet.shape)
