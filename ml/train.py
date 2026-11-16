from pathlib import Path
from torch.utils.data import Subset
from dataset import PairedAudioDataset

from sklearn.model_selection import train_test_split



def main():
    data_dir = Path(__file__).resolve().parent / "data"

    dataset = PairedAudioDataset(
        dry_path=data_dir / "DRY-with-markers/trainval/nam.input.wav",
        wet_path=data_dir / "audacity-distortion/trainval/nam.target.wav",
        chunk_size=4096,
    )

    #split data 80/20
    train_idx, val_idx = train_test_split(
        range(len(dataset)), 
        test_size=0.2, 
        shuffle=False,
        random_state=42
    )

    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)

    print("train chunks:", len(train_dataset))
    print("val chunks:", len(val_dataset))

    print("total chunks:", len(dataset))

if __name__ == "__main__":
    main()
