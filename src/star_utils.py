"""
Utility functions for star detection.
"""

import torch
import torch.nn.functional as F

import numpy as np
import sep


def detect_stars(img, thresh=4.0, max_width=1.6, edge=2.0, pad=1.0):
    img = np.ascontiguousarray(img, dtype=np.float32)
    bkg = sep.Background(img, bw=32, bh=32)
    data = img - bkg.back()
    rms = bkg.globalrms

    s = sep.extract(data, thresh, err=rms, minarea=5, deblend_cont=0.0005)
    hfr, _ = sep.flux_radius(data, s["x"], s["y"], np.full(len(s), 10.0), 0.5, subpix=5)

    snr = np.maximum(s["peak"] / rms, 1.0)
    elong = s["a"] / np.maximum(s["b"], 1e-3)
    good = (snr > 10) & (elong < 1.3)
    psf = np.median(hfr[good] if good.any() else hfr)
    sigma = psf / 1.1774

    # radius where a typical star of this brightness fades to edge * noise
    r_model = sigma * np.sqrt(2 * np.log(np.maximum(snr / edge, 1.5)))
    # radius of the pixels actually detected
    r_area = np.sqrt(s["npix"] / np.pi)

    xi = np.clip(s["x"].round().astype(int), 0, img.shape[1] - 1)
    yi = np.clip(s["y"].round().astype(int), 0, img.shape[0] - 1)
    saturated = (img[yi, xi] > 0.8 * img.max()) & (elong < 1.4)

    r = np.where(saturated, np.maximum(r_model, r_area), r_model) + pad
    keep = ((elong < 1.6) & (hfr < max_width * psf)) | saturated

    print(f"typical HFR {psf:.1f} px, largest radius {r[keep].max(initial=0):.0f} px")
    stars = np.column_stack([s["x"], s["y"], r])[keep]
    return torch.from_numpy(stars.astype(np.float32))  # (N, 3): x, y, radius


def mtf(x, m):
    # midtones transfer function: maps 0->0, m->0.5, 1->1
    return (m - 1) * x / ((2 * m - 1) * x - m)


def autostretch(img, target=0.25, clip=2.8):
    # img: (C, H, W) linear, in [0, 1]
    flat = img.flatten(1)
    med = flat.median(1).values
    mad = (flat - med[:, None]).abs().median(1).values
    black = (med - clip * 1.4826 * mad).clamp(0, 1)

    x = (img - black[:, None, None]) / (1 - black[:, None, None]).clamp(min=1e-8)
    x = x.clamp(0, 1)
    m = mtf((med - black).clamp(1e-6, 1), target)
    return mtf(x, m[:, None, None])


def circle_mask(shape, circles):
    h, w = shape
    mask = np.zeros(shape, dtype=bool)
    for cx, cy, r in circles:
        x0, x1 = max(int(cx - r), 0), min(int(cx + r) + 2, w)
        y0, y1 = max(int(cy - r), 0), min(int(cy + r) + 2, h)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask[y0:y1, x0:x1] |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    return mask


if __name__ == "__main__":
    # Load a fit file and convert it to a tensor for testing
    import numpy as np
    from astropy.io import fits

    # data/SHO.fit
    fits_file = "data/SHO.fit"
    with fits.open(fits_file) as hdul:
        image_data = hdul[0].data.astype(np.float32)
    # Normalize the image data to [0, 1]
    image_data -= image_data.min()
    image_data /= image_data.max()
    image_tensor = torch.from_numpy(image_data)
    if image_tensor.ndim == 2:
        image_tensor = image_tensor.unsqueeze(0)  # (1, H, W)

    gray = image_tensor.mean(0)
    stars = detect_stars(gray)
    star_mask = torch.from_numpy(circle_mask(gray.shape, stars)).float()[None]
    import matplotlib.pyplot as plt

    for title, img in [("Mask", star_mask), ("Image", autostretch(image_tensor))]:
        plt.figure()
        plt.imshow(
            img.permute(1, 2, 0).squeeze(-1)
            if img.shape[0] == 1
            else img.permute(1, 2, 0),
            cmap="gray",
            vmin=0,
            vmax=1,
        )
        plt.title(title)

    # Show red circles on the original image for detected stars
    plt.figure()
    plt.imshow(
        autostretch(image_tensor).permute(1, 2, 0).squeeze(-1),
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    for x, y, r in stars:
        circle = plt.Circle((x, y), r, color="red", fill=False, linewidth=1)
        plt.gca().add_artist(circle)

    plt.show()
