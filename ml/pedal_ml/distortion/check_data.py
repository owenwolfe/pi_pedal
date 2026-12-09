from torch.utils.data import DataLoader

from pedal_ml.dataset import PairedAudioDataset
from .paths import TRAIN_DRY, TRAIN_WET


# quick check with the distortion pair
def main():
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


if __name__ == "__main__":
    main()
