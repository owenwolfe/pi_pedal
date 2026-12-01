from pathlib import Path
from torch.utils.data import Subset, DataLoader
from dataset import PairedAudioDataset

import torch
from torch import nn

from model import AudioEffectModel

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

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
    )

    model = AudioEffectModel()

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    EPOCHS = 15

    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for dry_batch, wet_batch in train_loader:
            #learning updates
            optimizer.zero_grad()

            predicted_wet = model(dry_batch)
            loss = loss_fn(predicted_wet, wet_batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * dry_batch.size(0)

        avg_loss = total_loss / len(train_loader.dataset)

        # eval once per epoch, after all training batches
        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for dry_batch, wet_batch in val_loader:
                predicted_wet = model(dry_batch)
                loss = loss_fn(predicted_wet, wet_batch)
                total_val_loss += loss.item() * dry_batch.size(0)

        avg_val_loss = total_val_loss / len(val_loader.dataset)

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"Train: {avg_loss:.6f}, Val: {avg_val_loss:.6f}"
        )
        
        #save weights after each epoch
        model_dir = Path(__file__).resolve().parent / "models"
        model_dir.mkdir(exist_ok=True)

        torch.save(model.state_dict(), model_dir / "audio-effect.pt")
        print("Model saved.")

    print("input shape:", dry_batch.shape)
    print("target shape:", wet_batch.shape)
    print("predicted shape:", predicted_wet.shape)

if __name__ == "__main__":
    main()
