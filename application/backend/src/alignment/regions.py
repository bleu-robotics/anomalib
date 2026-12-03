# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Regions of an image from SAM2, without text: a grid of points to find candidates, a box to follow a part."""

import numpy as np
import torch


def deduplicate(masks: list[np.ndarray], max_iou: float = 0.5, max_containment: float = 0.6) -> list[int]:
    """Indices of the masks kept, largest first: a mask overlapping a kept one (IoU, or the share of it inside) is
    dropped."""
    kept: list[int] = []
    areas = [int(m.sum()) for m in masks]
    for i in sorted(range(len(masks)), key=lambda i: -areas[i]):
        dup = False
        for k in kept:
            inter = int((masks[i] & masks[k]).sum())
            if inter and (inter / int((masks[i] | masks[k]).sum()) > max_iou or inter / areas[i] > max_containment):
                dup = True
                break
        if not dup:
            kept.append(i)
    return kept


class RegionFinder:
    """SAM2's image predictor, prompted with positive points on a grid, or with a box."""

    def __init__(  # noqa: PLR0913
        self,
        model_id: str = "facebook/sam2.1-hiera-small",
        *,
        device: str | None = None,
        points_per_side: int = 16,
        points_per_batch: int = 64,
        min_object_score: float = 0.5,
        min_area: int = 200,
        max_area_frac: float = 0.6,
        keep: int = 40,
    ) -> None:
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: PLC0415  # heavy, only when aligning

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.predictor = SAM2ImagePredictor.from_pretrained(model_id, device=self.device)
        self.points_per_side, self.points_per_batch = points_per_side, points_per_batch
        self.min_object_score, self.min_area, self.max_area_frac, self.keep = (
            min_object_score,
            min_area,
            max_area_frac,
            keep,
        )

    def _autocast(self) -> torch.autocast:
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda"))

    def _decode(self, coords: torch.Tensor, labels: torch.Tensor, multimask: bool) -> tuple[torch.Tensor, ...]:
        """(masks at the image's size, object scores) for a batch of prompts.

        With multimask, the best of the decoder's three masks by its predicted IoU."""
        p = self.predictor
        sparse, dense = p.model.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)
        low, iou, _, objects = p.model.sam_mask_decoder(
            image_embeddings=p._features["image_embed"][-1].unsqueeze(0),
            image_pe=p.model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=multimask,
            repeat_image=len(coords) > 1,
            high_res_features=[f[-1].unsqueeze(0) for f in p._features["high_res_feats"]],
        )
        best = iou.argmax(1)
        low = low[torch.arange(len(low)), best][:, None]
        masks = p._transforms.postprocess_masks(low.float(), p._orig_hw[-1])[:, 0] > 0
        return masks, torch.sigmoid(objects.float()).reshape(-1)

    @torch.inference_mode()
    def grid(self, image: np.ndarray) -> list[np.ndarray]:  # noqa: PLR0914
        """Candidate regions of an RGB image, the most confident first."""
        h, w = image.shape[:2]
        n = self.points_per_side
        xs, ys = (np.arange(n) + 0.5) * (w / n), (np.arange(n) + 0.5) * (h / n)
        points = np.array([[x, y] for y in ys for x in xs], np.float32)
        found, scores = [], []
        with self._autocast():
            self.predictor.set_image(image)
            for start in range(0, len(points), self.points_per_batch):
                chunk = points[start : start + self.points_per_batch, None]
                _, coords, labels, _ = self.predictor._prep_prompts(
                    chunk, np.ones(chunk.shape[:2], np.int32), None, None, normalize_coords=True
                )
                masks, objects = self._decode(coords, labels, multimask=True)
                for m, s in zip(masks.cpu().numpy(), objects.cpu().numpy(), strict=True):
                    area = int(m.sum())
                    if s >= self.min_object_score and self.min_area <= area <= self.max_area_frac * h * w:
                        found.append(m)
                        scores.append(float(s))
        kept = deduplicate(found)
        kept.sort(key=lambda i: -scores[i])
        return [found[i] for i in kept[: self.keep]]

    @torch.inference_mode()
    def box(self, image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
        """The region inside a box (x1, y1, x2, y2) of an RGB image."""
        with self._autocast():
            self.predictor.set_image(image)
            _, coords, labels, _ = self.predictor._prep_prompts(
                np.array(box, np.float32).reshape(1, 2, 2), np.array([[2, 3]], np.int32), None, None, True
            )
            masks, _ = self._decode(coords, labels, multimask=False)
        return masks[0].cpu().numpy()
