"""
Lightning training module and single-image data.

image -> tiles -> tokens (star tokens ignored by the encoder) -> decoded -> image
Loss is on FAKE holes: star-free pixels we hide on purpose, so the truth is known.
Real star pixels never enter the loss.

Run:  python training.py data/SHO.fit
Logs: tensorboard --logdir logs
"""

import sys

import lightning as L
import numpy as np
import torch
from astropy.io import fits
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, Dataset

from src.models.perceiver import build_perceiver_model
from src.models.tokenizer import Tokenizer
from star_utils import circle_mask, detect_stars


class OneImageTiles(Dataset):
    """Train: random augmented crops left of the split. Val: fixed tiles right of it."""

    def __init__(self, img, mask, radii, train, size=64, length=4000, val_frac=0.15):
        self.img, self.mask, self.radii = img, mask, radii    # (C,H,W), (H,W)
        self.train, self.size = train, size
        _, H, W = img.shape
        split = W - max(size, int(W * val_frac))
        assert H >= size and split >= size, "image too small for this tile size"
        self.x_max = split - size
        self.density = len(radii) / (H * W)
        self.val = [(c, i, j)
                    for c in range(len(img))
                    for i in range(0, H - size + 1, size)
                    for j in range(split, W - size + 1, size)]
        self.length = length if train else len(self.val)

    def __len__(self):
        return self.length

    def __getitem__(self, k):
        s = self.size
        # validation is seeded, so every epoch sees the same holes
        rng = np.random.default_rng(None if self.train else k)
        if self.train:
            c = rng.integers(len(self.img))
            i = rng.integers(self.img.shape[1] - s + 1)
            j = rng.integers(self.x_max + 1)
        else:
            c, i, j = self.val[k]
        tile = self.img[c, i:i+s, j:j+s].copy()
        real = self.mask[i:i+s, j:j+s].copy()

        if self.train:
            turns = rng.integers(4)
            tile, real = np.rot90(tile, turns), np.rot90(real, turns)
            if rng.random() < 0.5:
                tile, real = np.fliplr(tile), np.fliplr(real)
            tile = tile * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1)

        n = max(int(rng.poisson(self.density * s * s)), 3)
        r = rng.choice(self.radii, n) if len(self.radii) else np.full(n, 4.0)
        circles = np.column_stack([rng.uniform(0, s, (n, 2)), np.clip(r, 2, s / 6)])
        fake = circle_mask((s, s), circles) & ~real

        return (torch.from_numpy(np.ascontiguousarray(tile, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(real)),
                torch.from_numpy(fake))


def load_data(path, size=64, batch_size=8):
    with fits.open(path) as hdul:
        x = np.nan_to_num(hdul[0].data.astype(np.float32))
    x = x[None] if x.ndim == 2 else x

    # detect once, on the linear image
    gray = x.mean(0)
    stars = np.asarray(detect_stars(gray), dtype=np.float32).reshape(-1, 3)
    mask = circle_mask(gray.shape, stars)
    print(f"{len(stars)} stars, {mask.mean():.1%} of pixels masked")

    # reversible asinh stretch, one set of parameters per channel
    black = np.median(x, axis=(1, 2), keepdims=True)
    mad = np.median(np.abs(x - black), axis=(1, 2), keepdims=True)
    y = np.arcsinh((x - black) / (10 * np.maximum(mad, 1e-8)))

    def loader(train):
        ds = OneImageTiles(y, mask, stars[:, 2], train, size)
        return DataLoader(ds, batch_size, shuffle=train, num_workers=4)

    return loader(True), loader(False)


class TrainingModule(L.LightningModule):
    def __init__(self, model, lr=3e-4):
        super().__init__()
        self.model = model
        self.lr = lr
        self.tokenizer = Tokenizer()

    def forward(self, img, hidden):
        """img, hidden: (B, H, W) -> prediction (B, H, W)"""
        tokens, queries = self.tokenizer.tokenize(img[:, None], hidden)
        return self.model(tokens, queries).reshape(img.shape)

    def _step(self, batch):
        img, real, fake = batch
        pred = self(img, real | fake)
        n = fake.sum().clamp(min=1)
        loss = ((pred - img).abs() * fake).sum() / n
        return loss, pred, n

    def training_step(self, batch, batch_idx):
        loss = self._step(batch)[0]
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        img, real, fake = batch
        loss, pred, n = self._step(batch)
        # baseline: fill each hole with the tile's visible median
        visible = img.masked_fill(real | fake, float("nan")).flatten(1)
        fill = visible.nanmedian(1).values.nan_to_num()[:, None, None]
        baseline = ((fill - img).abs() * fake).sum() / n
        self.log_dict({"val/loss": loss, "val/baseline": baseline},
                      prog_bar=True, batch_size=len(img))

        if batch_idx == 0 and hasattr(self.logger, "experiment"):
            hidden = real[0] | fake[0]
            out = torch.where(hidden, pred[0], img[0])
            panel = torch.cat([img[0], img[0].masked_fill(hidden, 0), out], dim=1)
            panel = ((panel + 1) / 5).clamp(0, 1)     # display only
            self.logger.experiment.add_image(
                "val/target_input_output", panel[None], self.global_step)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=0.05)
        sch = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.lr, total_steps=self.trainer.estimated_stepping_batches)
        return [opt], [{"scheduler": sch, "interval": "step"}]


if __name__ == "__main__":
    train_dl, val_dl = load_data(sys.argv[1])
    trainer = L.Trainer(
        max_epochs=50,
        logger=TensorBoardLogger("logs", name="star_removal"),
        callbacks=[ModelCheckpoint(monitor="val/loss", save_last=True),
                   LearningRateMonitor()],
        gradient_clip_val=1.0,
        log_every_n_steps=10,
    )
    trainer.fit(TrainingModule(build_perceiver_model()), train_dl, val_dl)