"""Section V-A, V-B & Fig. 8: Dual-Stream Swin-T + YOLOv10 Hybrid Detector.

Architecture:
  - YOLOv10 branch (default yolov10s, COCO-pretrained, nc=5) processes Stream A
    (or Stream B when stream_mode='stream_b'), preserving its PAN neck,
    NMS-free v10Detect head, and E2EDetectLoss (consistent dual assignment).
  - Swin-T encoder(s) (ImageNet-22k pretrained via timm) extract Stage 2
    (stride 8, C=192) and Stage 3 (stride 16, C=384) feature maps.
  - Optional DPGWA (Section V-C) refines local vs. 7x7 window context per stream.
  - Multi-Head Cross-Attention (Section V-D, SDPA-backed) or 1x1 concat fuses
    Stream A and Stream B tokens, then a 1x1 Conv + BN adapter projects fused
    maps into YOLOv10 P3 (layer 4) and P4 (layer 6); P5 (layer 10) is unchanged.
  - self.fused_p4 = nn.Identity() wraps the fused P4 tensor for Phase 5 Grad-CAM.
"""

from __future__ import annotations

import contextlib
from typing import Any

import timm
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.loss import E2EDetectLoss

from .cross_attention import CrossAttentionFusion
from .dpgwa import DPGWA


SWIN_STAGE_DIMS = (192, 384)
DEFAULT_SWIN_MODEL = "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k"


class SwinYOLOv10Hybrid(nn.Module):
    """Dual-Stream Swin Transformer + YOLOv10 Hybrid Detection Network."""

    P3_LAYER_IDX = 4
    P4_LAYER_IDX = 6
    P5_LAYER_IDX = 10

    def __init__(
        self,
        num_classes: int = 5,
        yolo_variant: str = "yolov10s",
        swin_model_name: str = DEFAULT_SWIN_MODEL,
        img_size: int = 640,
        stream_mode: str = "dual",
        fusion_mode: str = "cross_attn",
        use_dpgwa: bool = True,
        share_swin_weights: bool = False,
        pretrained_yolo: bool = True,
        pretrained_swin: bool = True,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        if stream_mode not in {"dual", "stream_a", "stream_b", "yolo_only"}:
            raise ValueError(f"Unsupported stream_mode: {stream_mode!r}")
        if fusion_mode not in {"cross_attn", "concat"}:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode!r}")

        self.num_classes = num_classes
        self.yolo_variant = yolo_variant
        self.swin_model_name = swin_model_name
        self.img_size = img_size
        self.stream_mode = stream_mode
        self.fusion_mode = fusion_mode
        self.use_dpgwa = use_dpgwa
        self.share_swin_weights = share_swin_weights

        # Build authentic YOLOv10 DetectionModel and preserve E2EDetectLoss compatibility
        self.yolo = DetectionModel(f"{yolo_variant}.yaml", nc=num_classes, verbose=False)
        self.yolo.args = DEFAULT_CFG
        if pretrained_yolo:
            coco_yolo = YOLO(f"{yolo_variant}.pt")
            self.yolo.load(coco_yolo.model, verbose=False)

        yolo_p3_ch, yolo_p4_ch = self._infer_yolo_p3_p4_channels()
        self.yolo_p3_ch = yolo_p3_ch
        self.yolo_p4_ch = yolo_p4_ch
        # Initialized lazily on the active model device because E2EDetectLoss is not an nn.Module.
        self.criterion: E2EDetectLoss | None = None

        # ImageNet normalization buffers for timm Swin-T encoders
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        # Explicit identity hook target right after P4 residual fusion (Phase 5 Grad-CAM)
        self.fused_p4 = nn.Identity()

        self.swin_a: nn.Module | None = None
        self.swin_b: nn.Module | None = None
        self.dpgwa_a_p3: DPGWA | None = None
        self.dpgwa_a_p4: DPGWA | None = None
        self.dpgwa_b_p3: DPGWA | None = None
        self.dpgwa_b_p4: DPGWA | None = None
        self.fusion_p3: nn.Module | None = None
        self.fusion_p4: nn.Module | None = None
        self.res_scale_p3: nn.Parameter | None = None
        self.res_scale_p4: nn.Parameter | None = None

        if stream_mode != "yolo_only":
            # Gentle 0.1 initial residual scale preserves COCO-pretrained YOLOv10 neck/head at Epoch 1
            self.res_scale_p3 = nn.Parameter(torch.tensor(0.1))
            self.res_scale_p4 = nn.Parameter(torch.tensor(0.1))
            self._build_swin_and_fusion_modules(
                swin_model_name=swin_model_name,
                img_size=img_size,
                pretrained_swin=pretrained_swin,
                stream_mode=stream_mode,
                fusion_mode=fusion_mode,
                use_dpgwa=use_dpgwa,
                share_swin_weights=share_swin_weights,
                yolo_p3_ch=yolo_p3_ch,
                yolo_p4_ch=yolo_p4_ch,
                num_heads=num_heads,
            )

        self.latest_pyramid_shapes: dict[str, tuple[int, ...]] = {}

    @torch.no_grad()
    def _infer_yolo_p3_p4_channels(self) -> tuple[int, int]:
        """Probe YOLOv10 layers 0..P4 to extract exact P3 and P4 channel counts."""
        was_training = self.yolo.training
        self.yolo.eval()
        x = torch.zeros(1, 3, 64, 64)
        outputs: list[torch.Tensor] = []
        for idx, layer in enumerate(self.yolo.model):
            x_in = x if layer.f == -1 else (
                outputs[layer.f] if isinstance(layer.f, int) else [x if j == -1 else outputs[j] for j in layer.f]
            )
            x = layer(x_in)
            outputs.append(x)
            if idx == self.P4_LAYER_IDX:
                break
        if was_training:
            self.yolo.train()
        return int(outputs[self.P3_LAYER_IDX].shape[1]), int(outputs[self.P4_LAYER_IDX].shape[1])

    def _create_swin_encoder(self, model_name: str, img_size: int, pretrained: bool) -> nn.Module:
        """Create a timm Swin-T encoder returning Stage 2 (C=192) and Stage 3 (C=384) maps."""
        return timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2),
            img_size=img_size,
            strict_img_size=False,
        )

    def _build_swin_and_fusion_modules(
        self,
        swin_model_name: str,
        img_size: int,
        pretrained_swin: bool,
        stream_mode: str,
        fusion_mode: str,
        use_dpgwa: bool,
        share_swin_weights: bool,
        yolo_p3_ch: int,
        yolo_p4_ch: int,
        num_heads: int,
    ) -> None:
        c_p3, c_p4 = SWIN_STAGE_DIMS
        if stream_mode == "dual":
            self.swin_a = self._create_swin_encoder(swin_model_name, img_size, pretrained_swin)
            self.swin_b = (
                self.swin_a
                if share_swin_weights
                else self._create_swin_encoder(swin_model_name, img_size, pretrained_swin)
            )
            if use_dpgwa:
                self.dpgwa_a_p3 = DPGWA(c_p3)
                self.dpgwa_a_p4 = DPGWA(c_p4)
                self.dpgwa_b_p3 = DPGWA(c_p3)
                self.dpgwa_b_p4 = DPGWA(c_p4)
            self.fusion_p3 = CrossAttentionFusion(c_p3, yolo_p3_ch, fusion_mode=fusion_mode, num_heads=num_heads)
            self.fusion_p4 = CrossAttentionFusion(c_p4, yolo_p4_ch, fusion_mode=fusion_mode, num_heads=num_heads)
        elif stream_mode == "stream_a":
            self.swin_a = self._create_swin_encoder(swin_model_name, img_size, pretrained_swin)
            if use_dpgwa:
                self.dpgwa_a_p3 = DPGWA(c_p3)
                self.dpgwa_a_p4 = DPGWA(c_p4)
            self.fusion_p3 = self._make_adapter(c_p3, yolo_p3_ch)
            self.fusion_p4 = self._make_adapter(c_p4, yolo_p4_ch)
        elif stream_mode == "stream_b":
            self.swin_b = self._create_swin_encoder(swin_model_name, img_size, pretrained_swin)
            if use_dpgwa:
                self.dpgwa_b_p3 = DPGWA(c_p3)
                self.dpgwa_b_p4 = DPGWA(c_p4)
            self.fusion_p3 = self._make_adapter(c_p3, yolo_p3_ch)
            self.fusion_p4 = self._make_adapter(c_p4, yolo_p4_ch)

    @staticmethod
    def _make_adapter(in_ch: int, out_ch: int) -> nn.Sequential:
        """1x1 Conv + BatchNorm adapter for single-stream ablation."""
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def _encode_swin(self, encoder: nn.Module, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize [0, 1] RGB tensor and extract NCHW Swin Stage 2 (P3) & Stage 3 (P4) maps."""
        normed = (img - self.im_mean) / self.im_std
        feats = encoder(normed)
        # timm Swin FeatureListNet outputs channels-last (B, H, W, C)
        f_p3 = feats[0].permute(0, 3, 1, 2).contiguous()
        f_p4 = feats[1].permute(0, 3, 1, 2).contiguous()
        return f_p3, f_p4

    def _compute_fusion_deltas(
        self,
        img_a: torch.Tensor,
        img_b: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Swin encoder(s), DPGWA, and cross-attention/adapter to get P3 & P4 residuals."""
        if self.stream_mode == "dual":
            assert self.swin_a is not None and self.swin_b is not None
            assert self.fusion_p3 is not None and self.fusion_p4 is not None
            b_in = img_b if img_b is not None else img_a
            fa_p3, fa_p4 = self._encode_swin(self.swin_a, img_a)
            fb_p3, fb_p4 = self._encode_swin(self.swin_b, b_in)
            if self.use_dpgwa:
                assert self.dpgwa_a_p3 and self.dpgwa_a_p4 and self.dpgwa_b_p3 and self.dpgwa_b_p4
                fa_p3 = self.dpgwa_a_p3(fa_p3)
                fa_p4 = self.dpgwa_a_p4(fa_p4)
                fb_p3 = self.dpgwa_b_p3(fb_p3)
                fb_p4 = self.dpgwa_b_p4(fb_p4)
            return self.fusion_p3(fa_p3, fb_p3), self.fusion_p4(fa_p4, fb_p4)

        if self.stream_mode == "stream_a":
            assert self.swin_a is not None and self.fusion_p3 is not None and self.fusion_p4 is not None
            fa_p3, fa_p4 = self._encode_swin(self.swin_a, img_a)
            if self.use_dpgwa:
                assert self.dpgwa_a_p3 and self.dpgwa_a_p4
                fa_p3 = self.dpgwa_a_p3(fa_p3)
                fa_p4 = self.dpgwa_a_p4(fa_p4)
            return self.fusion_p3(fa_p3), self.fusion_p4(fa_p4)

        # stream_mode == "stream_b"
        assert self.swin_b is not None and self.fusion_p3 is not None and self.fusion_p4 is not None
        b_in = img_b if img_b is not None else img_a
        fb_p3, fb_p4 = self._encode_swin(self.swin_b, b_in)
        if self.use_dpgwa:
            assert self.dpgwa_b_p3 and self.dpgwa_b_p4
            fb_p3 = self.dpgwa_b_p3(fb_p3)
            fb_p4 = self.dpgwa_b_p4(fb_p4)
        return self.fusion_p3(fb_p3), self.fusion_p4(fb_p4)

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor | None = None) -> Any:
        """Forward pass through YOLOv10 backbone, Swin/DPGWA/CrossAttn fusion at P3 & P4, PAN neck, and v10Detect."""
        yolo_input = (img_b if img_b is not None else img_a) if self.stream_mode == "stream_b" else img_a
        layers = self.yolo.model
        cache: list[torch.Tensor] = []
        x = yolo_input

        # Run YOLOv10 backbone through P5 (layers 0..10)
        for idx in range(self.P5_LAYER_IDX + 1):
            layer = layers[idx]
            x_in = x if layer.f == -1 else (
                cache[layer.f] if isinstance(layer.f, int) else [x if j == -1 else cache[j] for j in layer.f]
            )
            x = layer(x_in)
            cache.append(x)

        # Inject Swin + DPGWA + Cross-Attention residuals into P3 (layer 4) and P4 (layer 6); P5 unchanged
        if self.stream_mode != "yolo_only":
            assert self.res_scale_p3 is not None and self.res_scale_p4 is not None
            delta_p3, delta_p4 = self._compute_fusion_deltas(img_a, img_b)
            cache[self.P3_LAYER_IDX] = cache[self.P3_LAYER_IDX] + self.res_scale_p3 * delta_p3
            cache[self.P4_LAYER_IDX] = self.fused_p4(cache[self.P4_LAYER_IDX] + self.res_scale_p4 * delta_p4)
        else:
            cache[self.P4_LAYER_IDX] = self.fused_p4(cache[self.P4_LAYER_IDX])

        self.latest_pyramid_shapes = {
            "P3": tuple(cache[self.P3_LAYER_IDX].shape),
            "P4": tuple(cache[self.P4_LAYER_IDX].shape),
            "P5": tuple(cache[self.P5_LAYER_IDX].shape),
        }

        # Run PAN neck and v10Detect head (layers 11..23)
        x = cache[-1]
        for idx in range(self.P5_LAYER_IDX + 1, len(layers)):
            layer = layers[idx]
            x_in = x if layer.f == -1 else (
                cache[layer.f] if isinstance(layer.f, int) else [x if j == -1 else cache[j] for j in layer.f]
            )
            x = layer(x_in)
            cache.append(x)

        return x

    def _get_criterion(self) -> E2EDetectLoss:
        """Return E2EDetectLoss bound to the current device of self.yolo."""
        model_device = next(self.yolo.parameters()).device
        if self.criterion is None or self.criterion.one2many.device != model_device:
            self.criterion = E2EDetectLoss(self.yolo)
        return self.criterion

    def compute_loss(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute authentic YOLOv10 E2EDetectLoss in FP32 on the active model device."""
        criterion = self._get_criterion()
        model_device = next(self.yolo.parameters()).device

        def _to_fp32(obj: Any) -> Any:
            if torch.is_tensor(obj):
                return obj.float()
            if isinstance(obj, list):
                return [_to_fp32(item) for item in obj]
            if isinstance(obj, tuple):
                return tuple(_to_fp32(item) for item in obj)
            if isinstance(obj, dict):
                return {k: _to_fp32(v) for k, v in obj.items()}
            return obj

        ctx = torch.amp.autocast(device_type="cuda", enabled=False) if model_device.type == "cuda" else contextlib.nullcontext()
        with ctx:
            return criterion(_to_fp32(preds), batch)

    def _active_swin_encoders(self) -> list[tuple[str, nn.Module]]:
        encoders: list[tuple[str, nn.Module]] = []
        if self.swin_a is not None:
            encoders.append(("swin_a", self.swin_a))
        if self.swin_b is not None and self.swin_b is not self.swin_a:
            encoders.append(("swin_b", self.swin_b))
        return encoders

    def freeze_swin_encoders(self) -> None:
        """Phase 1: Freeze all parameters of the Swin-T encoder(s)."""
        for _, encoder in self._active_swin_encoders():
            for param in encoder.parameters():
                param.requires_grad = False

    def unfreeze_last_swin_blocks(self, num_blocks: int = 4) -> list[str]:
        """Phase 2: Keep early Swin layers frozen and unfreeze only the last `num_blocks` Swin blocks."""
        self.freeze_swin_encoders()
        unfrozen_names: list[str] = []

        for enc_name, encoder in self._active_swin_encoders():
            block_entries: list[tuple[str, nn.Module]] = []
            for stage_name in ("layers_0", "layers_1", "layers_2"):
                stage = getattr(encoder, stage_name, None)
                if stage is None or not hasattr(stage, "blocks"):
                    continue
                for b_idx, block in enumerate(stage.blocks):
                    block_entries.append((f"{enc_name}.{stage_name}.blocks.{b_idx}", block))

            for full_name, block in block_entries[-num_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True
                unfrozen_names.append(full_name)

        return unfrozen_names

    def parameter_groups(self, lr_main: float, lr_swin: float, weight_decay: float) -> list[dict[str, Any]]:
        """Split trainable parameters into main (YOLO+DPGWA+CrossAttn+Adapters) and unfrozen Swin groups."""
        swin_param_ids: set[int] = set()
        swin_params: list[nn.Parameter] = []
        for _, encoder in self._active_swin_encoders():
            for param in encoder.parameters():
                swin_param_ids.add(id(param))
                if param.requires_grad:
                    swin_params.append(param)

        main_params = [
            param
            for param in self.parameters()
            if param.requires_grad and id(param) not in swin_param_ids
        ]

        groups: list[dict[str, Any]] = []
        if main_params:
            groups.append({"params": main_params, "lr": lr_main, "weight_decay": weight_decay, "name": "main"})
        if swin_params:
            groups.append({"params": swin_params, "lr": lr_swin, "weight_decay": weight_decay, "name": "swin_unfrozen"})
        return groups
