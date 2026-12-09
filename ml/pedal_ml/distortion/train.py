import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

from pedal_ml.dataset import PairedAudioDataset
from .model import AudioEffectModel
from .paths import CHECKPOINT, TRAIN_DRY, TRAIN_WET


def main():
    dataset = PairedAudioDataset(
        dry_path=TRAIN_DRY,
        wet_path=TRAIN_WET,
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
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)

        torch.save(model.state_dict(), CHECKPOINT)
        print("Model saved.")

    print("input shape:", dry_batch.shape)
    print("target shape:", wet_batch.shape)
    print("predicted shape:", predicted_wet.shape)

if __name__ == "__main__":
    main()
