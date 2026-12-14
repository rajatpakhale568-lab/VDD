"""Grad-CAM explainability visualizations for EfficientNet-B0 severity crops."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

from ml.src.dataset.constants import IMAGE_EXTENSIONS, ML_ROOT
from ml.src.severity.dataset import build_transforms
from ml.src.severity.evaluate import DEFAULT_SEVERITY_WEIGHTS, load_severity_checkpoint
from ml.src.severity.make_crops import DEFAULT_SEVERITY_DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_GRADCAM_DIR: Path = ML_ROOT / "reports" / "gradcam"


class GradCAM:
    """Gradient-weighted Class Activation Mapping for PyTorch CNN models."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: torch.nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        self._activations = out.detach()

    def _save_gradient(
        self,
        _module: torch.nn.Module,
        _grad_in: tuple,
        grad_out: tuple[torch.Tensor, ...],
    ) -> None:
        self._gradients = grad_out[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> tuple[np.ndarray, int, float]:
        """Compute normalized Grad-CAM heatmap in `[0, 1]`, predicted class, and confidence."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1)

        pred_idx = int(probs.argmax(dim=1).item())
        cls_idx = pred_idx if target_class is None else int(target_class)
        confidence = float(probs[0, pred_idx].item())

        score = logits[0, cls_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=False)[0]
        cam = torch.relu(cam).cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        return cam.astype(np.float32), pred_idx, confidence

    def close(self) -> None:
        """Remove registered PyTorch hooks."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def render_gradcam_overlay(
    image_bgr: np.ndarray,
    heatmap: np.ndarray,
    label_text: str,
    alpha: float = 0.45,
) -> np.ndarray:
    """Create a side-by-side `[Original | Grad-CAM Overlay]` visualization."""
    h, w = image_bgr.shape[:2]
    resized_cam = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_uint8 = np.uint8(np.clip(resized_cam * 255.0, 0, 255))
    colored_cam = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(image_bgr, 1.0 - alpha, colored_cam, alpha, 0.0)
    cv2.putText(
        overlay,
        label_text,
        (8, max(22, int(h * 0.12))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    return np.hstack([image_bgr, overlay])


def generate_gradcam_for_images(
    image_paths: list[Path],
    weights_path: Path = DEFAULT_SEVERITY_WEIGHTS,
    output_dir: Path = DEFAULT_GRADCAM_DIR,
    device_override: Optional[str] = None,
) -> list[Path]:
    """Generate Grad-CAM overlay images for `image_paths` and save them to `output_dir`."""
    device = torch.device(device_override) if device_override else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model, class_names, img_size = load_severity_checkpoint(weights_path, device=device)
    transform = build_transforms(img_size=img_size, is_train=False)

    # EfficientNet-B0's final convolutional block lives at model.features[-1]
    target_layer = model.features[-1]
    cam_extractor = GradCAM(model, target_layer)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    try:
        for img_path in image_paths:
            orig_bgr = cv2.imread(str(img_path))
            if orig_bgr is None:
                continue
            with Image.open(img_path) as pil_img:
                tensor = transform(pil_img.convert("RGB")).unsqueeze(0).to(device)

            heatmap, pred_idx, conf = cam_extractor.generate(tensor)
            pred_label = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
            vis = render_gradcam_overlay(
                orig_bgr,
                heatmap,
                label_text=f"{pred_label} ({conf:.2f})",
            )
            out_path = output_dir / f"{img_path.stem}_gradcam.jpg"
            cv2.imwrite(str(out_path), vis)
            saved.append(out_path)
    finally:
        cam_extractor.close()

    logger.info("Saved %d Grad-CAM visualizations -> %s", len(saved), output_dir)
    return saved


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for Grad-CAM generation."""
    parser = argparse.ArgumentParser(description="Generate Grad-CAM overlays for severity crops.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_SEVERITY_WEIGHTS, help="Trained severity weights.")
    parser.add_argument("--image", type=Path, default=None, help="Single crop image path.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_SEVERITY_DATA_DIR / "test",
        help="Directory of sample crops (scanned recursively).",
    )
    parser.add_argument("--num-samples", type=int, default=12, help="Max sample crops to visualize.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_GRADCAM_DIR, help="Output directory.")
    parser.add_argument("--device", default=None, help="Device override (cuda, cpu).")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for Grad-CAM visualization."""
    args = parse_args(argv)
    if args.image is not None:
        targets = [args.image]
    else:
        targets = sorted(
            p
            for p in args.input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )[: args.num_samples]

    if not targets:
        logger.warning("No crop images found for Grad-CAM.")
        return 0

    generate_gradcam_for_images(
        image_paths=targets,
        weights_path=args.weights,
        output_dir=args.output_dir,
        device_override=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
