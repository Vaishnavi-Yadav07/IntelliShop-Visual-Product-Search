"""Image embedding adapters; both index and query must use the same adapter."""
from functools import lru_cache
from io import BytesIO
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD = 8 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 20_000_000


def decode_image(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_UPLOAD:
        raise ValueError("Select a non-empty image smaller than 8 MB.")
    try:
        with Image.open(BytesIO(data)) as im:
            if im.width * im.height > 20_000_000:
                raise ValueError("Image exceeds 20 megapixels.")
            return ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or unsupported image.") from exc


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float32)
    if not np.isfinite(vector).all():
        raise ValueError("Non-finite embedding.")
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    if (length <= 0).any():
        raise ValueError("Zero-length embedding.")
    return vector / length


def histogram(image):
    """Small offline baseline for demo purposes, not a trained CNN."""
    pixels = np.asarray(image.resize((128, 128)).convert("RGB"))
    hist = [np.histogram(pixels[:, :, c], bins=16, range=(0, 256))[0]
            for c in range(3)]
    return normalize(np.concatenate(hist))


@lru_cache(maxsize=1)
def resnet_encoder():
    # Optional dependencies; first use downloads official pretrained weights.
    import torch
    from torchvision.models import resnet50, ResNet50_Weights
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    return model.eval(), weights.transforms()


def embed(image, mode="histogram"):
    if mode == "histogram":
        return histogram(image)
    if mode == "resnet50":
        import torch
        model, preprocess = resnet_encoder()
        with torch.inference_mode():
            vector = model(preprocess(image).unsqueeze(0)).flatten().cpu().numpy()
        return normalize(vector)
    raise ValueError("Unsupported embedding mode.")
