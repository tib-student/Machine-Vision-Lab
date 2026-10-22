"""Shared CLIP utilities: model registry, loading, image/text encoding, contrastive loss.

Every other module (indexer, search, evaluation, UI) uses these functions, so
pinned model revisions, preprocessing, normalization, and embedding dimensions
are defined in one place. Indexing and search must use the *same* model;
otherwise image and text vectors do not live in the same embedding space.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".cache" / "huggingface"


@dataclass(frozen=True)
class ClipModelSpec:
    """Pinned configuration for one CLIP model variant."""

    key: str
    display_name: str
    model_id: str
    revision: str
    embedding_dim: int
    patch_size: int
    params_m: float
    description: str


CLIP_MODELS: dict[str, ClipModelSpec] = {
    "tinyclip-40m": ClipModelSpec(
        key="tinyclip-40m",
        display_name="TinyCLIP-ViT-40M/32",
        model_id="wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M",
        revision="95ec8197b3f2fe7f747865c61ca556cf0768b2f7",
        embedding_dim=512,
        patch_size=32,
        params_m=59.0,
        description="Compact distilled CLIP (LAION-400M, 32x32 patches, 512-D)",
    ),
    "clip-b32": ClipModelSpec(
        key="clip-b32",
        display_name="CLIP ViT-B/32",
        model_id="openai/clip-vit-base-patch32",
        revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        embedding_dim=512,
        patch_size=32,
        params_m=151.3,
        description="Baseline OpenAI CLIP (32x32 patches, 512-D)",
    ),
    "clip-b16": ClipModelSpec(
        key="clip-b16",
        display_name="CLIP ViT-B/16",
        model_id="openai/clip-vit-base-patch16",
        revision="57c216476eefef5ab752ec549e440a49ae4ae5f3",
        embedding_dim=512,
        patch_size=16,
        params_m=149.6,
        description="Fine-patch OpenAI CLIP (16x16 patches, 4x tokens, 512-D)",
    ),
    "clip-l14": ClipModelSpec(
        key="clip-l14",
        display_name="CLIP ViT-L/14",
        model_id="openai/clip-vit-large-patch14",
        revision="32bd64288804d66eefd0ccbe215aa642df71cc41",
        embedding_dim=768,
        patch_size=14,
        params_m=427.6,
        description="Large OpenAI CLIP (14x14 patches, 24 ViT layers, 768-D)",
    ),
}

DEFAULT_MODEL_KEY = "clip-b32"
MODEL_ID = CLIP_MODELS[DEFAULT_MODEL_KEY].model_id
MODEL_REVISION = CLIP_MODELS[DEFAULT_MODEL_KEY].revision
EMBEDDING_DIM = CLIP_MODELS[DEFAULT_MODEL_KEY].embedding_dim


def get_model_spec(model_key: str) -> ClipModelSpec:
    """Return the pinned :class:`ClipModelSpec` for ``model_key``."""
    if model_key not in CLIP_MODELS:
        raise ValueError(f"Unknown CLIP model key {model_key!r}. Choose from: {', '.join(CLIP_MODELS)}")
    return CLIP_MODELS[model_key]


def resolve_model_key(model_id: str | None, model_revision: str | None = None) -> str | None:
    """Find the registry key matching ``model_id`` (and optionally ``model_revision``)."""
    for key, spec in CLIP_MODELS.items():
        if spec.model_id == model_id and (model_revision is None or spec.revision == model_revision):
            return key
    return None


@dataclass
class ClipBundle:
    """A loaded CLIP model together with its processor, device and embedding dimension."""

    model: CLIPModel
    processor: CLIPProcessor
    device: str
    model_id: str = MODEL_ID
    revision: str = MODEL_REVISION
    embedding_dim: int = EMBEDDING_DIM
    model_key: str = DEFAULT_MODEL_KEY


def select_device(requested: str | None = None) -> str:
    """Return ``requested`` or ``"cuda"`` if available, otherwise ``"cpu"``."""
    if requested:
        if requested == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_clip_processor(model_id: str, revision: str, cache_dir: Path) -> CLIPProcessor:
    """Load consistent Pillow image preprocessing + tokenizer across all CLIP models.

    Some community checkpoints (e.g., TinyCLIP) ship ``tokenizer.json`` without
    ``vocab.json``, which breaks ``use_fast=False`` on ``CLIPProcessor``. Loading
    ``CLIPImageProcessor(use_fast=False)`` and ``AutoTokenizer`` separately
    avoids requiring ``torchvision`` while supporting both fast-only and slow
    tokenizers identically on Windows CPU and Colab GPU.
    """
    image_processor = CLIPImageProcessor.from_pretrained(
        model_id, revision=revision, cache_dir=cache_dir, use_fast=False
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=cache_dir)
    return CLIPProcessor(image_processor=image_processor, tokenizer=tokenizer)


def load_clip(
    device: str | None = None,
    cache_dir: Path = CACHE_DIR,
    model_key: str = DEFAULT_MODEL_KEY,
) -> ClipBundle:
    """Load a pinned pretrained CLIP model and processor in inference mode."""
    spec = get_model_spec(model_key)
    device = select_device(device)
    processor = _load_clip_processor(spec.model_id, spec.revision, cache_dir)
    model = CLIPModel.from_pretrained(spec.model_id, revision=spec.revision, cache_dir=cache_dir)
    model.to(device)
    model.eval()  # disables dropout etc.; we never train
    proj_dim = int(getattr(model.config, "projection_dim", spec.embedding_dim))
    if proj_dim != spec.embedding_dim:
        raise ValueError(f"Expected projection_dim={spec.embedding_dim} for {model_key}, got {proj_dim}.")
    return ClipBundle(
        model=model,
        processor=processor,
        device=device,
        model_id=spec.model_id,
        revision=spec.revision,
        embedding_dim=proj_dim,
        model_key=spec.key,
    )


def load_rgb_image(path: Path) -> Image.Image:
    """Open an image file, apply EXIF orientation and convert it to RGB.

    ``Image.load()`` forces full decoding, so truncated or corrupt files fail
    here (and can be logged) instead of later inside a batch.
    """
    with Image.open(path) as image:
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")


def l2_normalize(features: torch.Tensor) -> torch.Tensor:
    """Scale every row to unit L2 length: x_hat = x / ||x||_2."""
    norms = features.norm(dim=-1, keepdim=True)
    if torch.any(norms == 0):
        raise ValueError("Cannot normalize a zero vector.")
    return features / norms


def check_embeddings(features: np.ndarray, count: int, embedding_dim: int = EMBEDDING_DIM) -> None:
    """Validate shape, finiteness and unit norm of an embedding matrix."""
    if features.shape != (count, embedding_dim):
        raise ValueError(f"Unexpected embedding shape: {features.shape}, expected ({count}, {embedding_dim})")
    if not np.isfinite(features).all():
        raise ValueError("Embeddings contain non-finite values.")
    norms = np.linalg.norm(features, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Embeddings are not normalized.")


def encode_images(bundle: ClipBundle, images: Sequence[Image.Image]) -> np.ndarray:
    """Encode RGB images into normalized float32 embeddings of shape ``(N, D)``."""
    dim = getattr(bundle, "embedding_dim", EMBEDDING_DIM)
    if not images:
        return np.empty((0, dim), dtype=np.float32)
    inputs = bundle.processor(images=list(images), return_tensors="pt").to(bundle.device)
    with torch.inference_mode():
        features = bundle.model.get_image_features(**inputs)
        features = l2_normalize(features)
    result = features.cpu().numpy().astype(np.float32)
    check_embeddings(result, len(images), embedding_dim=dim)
    return result


def encode_texts(bundle: ClipBundle, texts: Sequence[str]) -> np.ndarray:
    """Encode text queries into normalized float32 embeddings of shape ``(N, D)``."""
    if any(not text.strip() for text in texts):
        raise ValueError("Queries must not be empty.")
    dim = getattr(bundle, "embedding_dim", EMBEDDING_DIM)
    inputs = bundle.processor(
        text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77
    ).to(bundle.device)
    with torch.inference_mode():
        features = bundle.model.get_text_features(**inputs)
        features = l2_normalize(features)
    result = features.cpu().numpy().astype(np.float32)
    check_embeddings(result, len(texts), embedding_dim=dim)
    return result


def compute_contrastive_loss(
    image_embeddings: np.ndarray,
    text_embeddings: np.ndarray,
    logit_scale: float,
    batch_size: int = 64,
) -> float:
    """Compute symmetric CLIP InfoNCE contrastive loss over deterministic mini-batches.

    For each batch of ``B`` paired image and text unit vectors, computes
    ``logits = logit_scale * (I @ T.T)`` and averages the image-to-text and
    text-to-image cross-entropy losses against the identity diagonal.
    """
    if image_embeddings.shape != text_embeddings.shape:
        raise ValueError(f"Shape mismatch: {image_embeddings.shape} vs {text_embeddings.shape}")
    n = image_embeddings.shape[0]
    if n < 2 or batch_size < 2:
        raise ValueError("Need at least 2 paired samples and batch_size >= 2 for contrastive loss.")
    if logit_scale <= 0:
        raise ValueError("logit_scale must be positive.")

    total_loss = 0.0
    total_samples = 0
    img_t = torch.from_numpy(image_embeddings.astype(np.float32, copy=False))
    txt_t = torch.from_numpy(text_embeddings.astype(np.float32, copy=False))
    for start in range(0, n, batch_size):
        ib = img_t[start:start + batch_size]
        tb = txt_t[start:start + batch_size]
        b = ib.shape[0]
        if b < 2:
            continue
        logits = float(logit_scale) * (ib @ tb.T)
        targets = torch.arange(b, dtype=torch.long)
        loss_i = F.cross_entropy(logits, targets)
        loss_t = F.cross_entropy(logits.T, targets)
        batch_loss = 0.5 * (loss_i + loss_t)
        total_loss += float(batch_loss.item()) * b
        total_samples += b
    return total_loss / total_samples
