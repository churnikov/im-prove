import os
from io import BytesIO
from functools import lru_cache
from typing import Any

import cv2
import gradio as gr
import numpy as np
import requests
import torch
import torch.nn as nn
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    StableDiffusionImg2ImgPipeline,
    UniPCMultistepScheduler,
)
from diffusers.utils import load_image
from PIL import Image, ImageDraw, ImageFilter
from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor


CLOTHING_LABELS = {
    "Hat": 1,
    "Sunglasses": 3,
    "Upper clothes": 4,
    "Skirt": 5,
    "Pants": 6,
    "Dress": 7,
    "Belt": 8,
    "Left shoe": 9,
    "Right shoe": 10,
    "Bag": 16,
    "Scarf": 17,
}

DEFAULT_PRESERVE_CLASSES = [
    "Hat",
    "Sunglasses",
    "Upper clothes",
    "Skirt",
    "Pants",
    "Dress",
    "Belt",
    "Left shoe",
    "Right shoe",
    "Scarf",
]

NEGATIVE_PROMPT = (
    "blurry, low quality, deformed, mutated, disfigured, ugly, distorted face, "
    "asymmetrical face, bad anatomy, bad hands, extra limbs, poorly drawn face, "
    "cloned face, artifact, jpeg artifacts, cartoon, anime, sketch, out of frame"
)

EDITOR_CANVAS_SIZE = (800, 800)
MASK_COLOR = "#00d278"
MASK_RGB = (0, 210, 120)
EDITOR_MASK_ALPHA = 165
PREVIEW_MASK_ALPHA = 165
EDITOR_MASK_OPACITY = EDITOR_MASK_ALPHA / 255


def _as_pil(image: Any) -> Image.Image | None:
    if image is None:
        return None
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    if isinstance(image, str):
        return load_image(image)
    return None


def _background_from_editor(editor_value: dict[str, Any] | None) -> Image.Image | None:
    if not editor_value:
        return None
    image = _as_pil(editor_value.get("background") or editor_value.get("composite"))
    return image.convert("RGB") if image is not None else None


def _resize_to_multiple_of_8(image: Image.Image, max_side: int = 1024) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    scale = min(1.0, max_side / max(width, height))
    new_width = max(8, int(width * scale) // 8 * 8)
    new_height = max(8, int(height * scale) // 8 * 8)
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def _mask_layer(mask: Image.Image, alpha: int = EDITOR_MASK_ALPHA) -> Image.Image:
    mask_l = mask.convert("L").point(lambda p: 255 if p > 127 else 0)
    overlay = Image.new("RGBA", mask_l.size, (*MASK_RGB, 0))
    overlay.putalpha(mask_l.point(lambda p: alpha if p else 0))
    return overlay


def _image_rect_on_canvas(
    image_size: tuple[int, int],
    canvas_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    image_width, image_height = image_size
    canvas_width, canvas_height = canvas_size
    scale = min(canvas_width / image_width, canvas_height / image_height)
    display_width = round(image_width * scale)
    display_height = round(image_height * scale)
    offset_x = (canvas_width - display_width) // 2
    offset_y = (canvas_height - display_height) // 2
    return offset_x, offset_y, display_width, display_height


def _mask_layer_on_canvas(
    mask: Image.Image,
    image_size: tuple[int, int],
    canvas_size: tuple[int, int] = EDITOR_CANVAS_SIZE,
) -> Image.Image:
    offset_x, offset_y, display_width, display_height = _image_rect_on_canvas(
        image_size,
        canvas_size,
    )
    overlay = _mask_layer(
        mask.resize((display_width, display_height), Image.Resampling.NEAREST)
    )
    layer = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    layer.paste(overlay, (offset_x, offset_y), overlay)
    return layer


def _canvas_point_to_image_point(
    point: tuple[int, int],
    image_size: tuple[int, int],
    canvas_size: tuple[int, int] = EDITOR_CANVAS_SIZE,
) -> tuple[int, int] | None:
    offset_x, offset_y, display_width, display_height = _image_rect_on_canvas(
        image_size,
        canvas_size,
    )
    x, y = point
    if not (offset_x <= x < offset_x + display_width and offset_y <= y < offset_y + display_height):
        return None
    image_width, image_height = image_size
    image_x = round((x - offset_x) * image_width / display_width)
    image_y = round((y - offset_y) * image_height / display_height)
    return (
        min(max(image_x, 0), image_width - 1),
        min(max(image_y, 0), image_height - 1),
    )


def _editor_value(background: Image.Image, mask: Image.Image | None = None) -> dict[str, Any]:
    background = background.convert("RGB")
    return {
        "background": background,
        "layers": [_mask_layer_on_canvas(mask, background.size)] if mask is not None else [],
        "composite": None,
    }


def _overlay_preview(image: Image.Image, mask: Image.Image | None) -> Image.Image:
    image = image.convert("RGBA")
    if mask is None:
        return image
    mask_l = mask.resize(image.size, Image.Resampling.NEAREST).convert("L")
    overlay = Image.new("RGBA", image.size, (*MASK_RGB, 0))
    overlay.putalpha(mask_l.point(lambda p: PREVIEW_MASK_ALPHA if p > 127 else 0))
    return Image.alpha_composite(image, overlay)


def _extract_mask(editor_value: dict[str, Any] | None, size: tuple[int, int]) -> Image.Image:
    if not editor_value:
        return Image.new("L", size, 0)

    layers = editor_value.get("layers") or []
    mask = Image.new("L", size, 0)
    for layer in layers:
        rgba = _as_pil(layer)
        if rgba is None:
            continue
        rgba = rgba.convert("RGBA")
        if rgba.size != size:
            offset_x, offset_y, display_width, display_height = _image_rect_on_canvas(
                size,
                rgba.size,
            )
            rgba = rgba.crop(
                (offset_x, offset_y, offset_x + display_width, offset_y + display_height)
            )
        rgba = rgba.resize(size, Image.Resampling.NEAREST)
        alpha = rgba.getchannel("A")
        mask = Image.fromarray(np.maximum(np.asarray(mask), np.asarray(alpha)).astype(np.uint8))

    return mask.point(lambda p: 255 if p > 24 else 0)


def _current_mask(
    editor_value: dict[str, Any] | None,
    mask_state: Image.Image | None,
    size: tuple[int, int],
) -> Image.Image:
    if editor_value and editor_value.get("layers"):
        return _extract_mask(editor_value, size)
    if mask_state is not None:
        return mask_state.resize(size, Image.Resampling.NEAREST).convert("L")
    return Image.new("L", size, 0)


def _feather(mask: Image.Image, radius: int) -> Image.Image:
    if radius <= 0:
        return mask.convert("L")
    return mask.convert("L").filter(ImageFilter.GaussianBlur(radius=radius))


def _shrink_mask(mask: Image.Image, pixels: int) -> Image.Image:
    mask_l = mask.convert("L").point(lambda p: 255 if p > 127 else 0)
    if pixels <= 0:
        return mask_l
    mask_array = np.asarray(mask_l)
    kernel = np.ones((pixels * 2 + 1, pixels * 2 + 1), np.uint8)
    return Image.fromarray(cv2.erode(mask_array, kernel, iterations=1), mode="L")


def _composite_mask(mask: Image.Image, edge_shrink: int, feather_radius: int) -> Image.Image:
    return _feather(_shrink_mask(mask, edge_shrink), feather_radius)


class ImageQualityImprover:
    def __init__(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the diffusion pipeline.")

        self.device = "cuda"
        self.dtype = torch.float16
        model_id = os.getenv("BASE_MODEL_ID", "emilianJR/epiCRealism")

        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-canny",
            torch_dtype=self.dtype,
        )
        self.pipe_controlnet = StableDiffusionControlNetPipeline.from_pretrained(
            model_id,
            controlnet=controlnet,
            safety_checker=None,
            torch_dtype=self.dtype,
        ).to(self.device)
        self.pipe_controlnet.scheduler = UniPCMultistepScheduler.from_config(
            self.pipe_controlnet.scheduler.config
        )

        self.pipe_regenerate = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            safety_checker=None,
        ).to(self.device)
        self.pipe_regenerate.scheduler = UniPCMultistepScheduler.from_config(
            self.pipe_regenerate.scheduler.config
        )

        self.image_processor = SegformerImageProcessor.from_pretrained(
            "mattmdjaga/segformer_b2_clothes"
        )
        self.clothes_seg_model = AutoModelForSemanticSegmentation.from_pretrained(
            "mattmdjaga/segformer_b2_clothes"
        ).to(self.device)
        self.clothes_seg_model.eval()

        self.esrgan = self._load_esrgan()

    def _load_esrgan(self) -> Any:
        weights_path = os.getenv("REALESRGAN_WEIGHTS", "weights/RealESRGAN_x4.pth")
        if not os.path.exists(weights_path):
            return None
        try:
            from realesrgan import RealESRGAN

            model = RealESRGAN(self.device, scale=4)
            model.load_weights(weights_path)
            return model
        except Exception:
            pass
        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer

            model = RRDBNet(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=64,
                num_block=23,
                num_grow_ch=32,
                scale=4,
            )
            upsampler = RealESRGANer(
                scale=4,
                model_path=weights_path,
                model=model,
                tile=0,
                tile_pad=10,
                pre_pad=0,
                half=True,
                gpu_id=0,
            )

            class _Adapter:
                def predict(self, image: Image.Image) -> Image.Image:
                    output, _ = upsampler.enhance(np.asarray(image.convert("RGB")), outscale=4)
                    return Image.fromarray(output)

            return _Adapter()
        except Exception:
            return None

    @torch.inference_mode()
    def smart_mask(
        self,
        image: Image.Image,
        preserve_classes: list[str],
        dilate: int,
    ) -> Image.Image:
        inputs = self.image_processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.clothes_seg_model(**inputs)
        logits = outputs.logits.float().cpu()
        upsampled_logits = nn.functional.interpolate(
            logits,
            size=image.size[::-1],
            mode="bilinear",
            align_corners=False,
        )
        pred_seg = upsampled_logits.argmax(dim=1)[0].numpy()
        class_ids = [CLOTHING_LABELS[name] for name in preserve_classes]
        mask = np.isin(pred_seg, class_ids).astype(np.uint8) * 255
        if dilate > 0:
            kernel = np.ones((dilate, dilate), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)
        return Image.fromarray(mask, mode="L")

    def make_canny(self, image: Image.Image, low_threshold: int, high_threshold: int) -> Image.Image:
        image_canny = cv2.Canny(np.asarray(image), low_threshold, high_threshold)
        image_canny = np.stack([image_canny] * 3, axis=2)
        return Image.fromarray(image_canny)

    def infer_age_gender(self, person_image: Image.Image) -> tuple[str, str]:
        try:
            from deepface import DeepFace

            result = DeepFace.analyze(
                img_path=np.asarray(person_image),
                actions=["age", "gender"],
                enforce_detection=False,
            )
            item = result[0] if isinstance(result, list) else result
            age = str(item.get("age", "30"))
            gender = item.get("dominant_gender", "female")
            gender = "male" if gender == "Man" else "female"
            return age, gender
        except Exception:
            return "30", "female"

    def build_prompt(
        self,
        age: str,
        gender: str,
        background: str,
        prompt_suffix: str,
    ) -> str:
        background_text = f", {background} background" if background.strip() else ""
        suffix = f", {prompt_suffix.strip()}" if prompt_suffix.strip() else ""
        return (
            f"A professional photograph of a {age}-year old {gender} fashion model"
            f"{background_text}, ultra-realistic, high detailed skin, realistic proportions, "
            f"sharp facial features, depth of field, soft natural light, cinematic photo, "
            f"85mm lens, dslr, photorealistic{suffix}"
        )

    @torch.inference_mode()
    def improve(
        self,
        image: Image.Image,
        preserve_mask: Image.Image,
        age: str,
        gender: str,
        background: str,
        prompt_suffix: str,
        canny_low: int,
        canny_high: int,
        control_steps: int,
        control_guidance: float,
        regenerate_strength: float,
        regenerate_guidance: float,
        feather_radius: int,
        edge_shrink: int,
        seed: int,
    ) -> tuple[Image.Image, Image.Image, Image.Image]:
        image = image.convert("RGB")
        preserve_mask = preserve_mask.resize(image.size, Image.Resampling.NEAREST)
        soft_mask = _composite_mask(preserve_mask, edge_shrink, feather_radius)

        if age == "Auto" or gender == "Auto":
            detected_age, detected_gender = self.infer_age_gender(image)
            if age == "Auto":
                age = detected_age
            if gender == "Auto":
                gender = detected_gender

        prompt = self.build_prompt(age, gender, background, prompt_suffix)
        generator = torch.Generator(device=self.device).manual_seed(seed) if seed >= 0 else None

        canny = self.make_canny(image, canny_low, canny_high)
        generated = self.pipe_controlnet(
            prompt=prompt,
            image=canny,
            num_inference_steps=control_steps,
            guidance_scale=control_guidance,
            negative_prompt=NEGATIVE_PROMPT,
            generator=generator,
        ).images[0].resize(image.size, Image.Resampling.LANCZOS)

        combined = Image.composite(image, generated, soft_mask)
        regenerated = self.pipe_regenerate(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=combined,
            strength=regenerate_strength,
            guidance_scale=regenerate_guidance,
            generator=generator,
        ).images[0].resize(image.size, Image.Resampling.LANCZOS)

        clothes_preserved = Image.composite(image, regenerated, soft_mask)
        if self.esrgan is not None:
            upscaled = self.esrgan.predict(clothes_preserved)
            upscaled_mask = preserve_mask.resize(upscaled.size, Image.Resampling.NEAREST)
            upscaled_original = image.resize(upscaled.size, Image.Resampling.LANCZOS)
            final = Image.composite(
                upscaled_original,
                upscaled,
                _composite_mask(upscaled_mask, edge_shrink * 4, feather_radius * 4),
            )
            final = final.resize(image.size, Image.Resampling.LANCZOS)
        else:
            final = clothes_preserved

        return canny, combined, final


@lru_cache(maxsize=1)
def get_model() -> ImageQualityImprover:
    return ImageQualityImprover()


def load_from_url(url: str) -> tuple[dict[str, Any], None, None, None]:
    if not url.strip():
        raise gr.Error("Enter an image URL first.")
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content)).convert("RGB")
    except Exception:
        image = load_image(url).convert("RGB")
    image = _resize_to_multiple_of_8(image)
    return _editor_value(image), None, None, None


def generate_smart_mask(
    editor_value: dict[str, Any] | None,
    preserve_classes: list[str],
    dilation: int,
) -> tuple[dict[str, Any], Image.Image, Image.Image, Image.Image]:
    image = _background_from_editor(editor_value)
    if image is None:
        raise gr.Error("Upload an image first.")
    if not preserve_classes:
        raise gr.Error("Select at least one class to preserve.")
    image = _resize_to_multiple_of_8(image)
    mask = get_model().smart_mask(image, preserve_classes, dilation)

    return _editor_value(image, mask), mask, _overlay_preview(image, mask), mask


def clear_mask(editor_value: dict[str, Any] | None) -> tuple[dict[str, Any], Image.Image, Image.Image, Image.Image]:
    image = _background_from_editor(editor_value)
    if image is None:
        raise gr.Error("Upload an image first.")
    mask = Image.new("L", image.size, 0)
    return _editor_value(image), mask, _overlay_preview(image, mask), mask


def preview_mask(
    editor_value: dict[str, Any] | None,
    mask_state: Image.Image | None,
) -> tuple[Image.Image | None, Image.Image | None]:
    image = _background_from_editor(editor_value)
    if image is None:
        return None, None
    mask = _current_mask(editor_value, mask_state, image.size)
    return _overlay_preview(image, mask), mask


def run_improvement(
    editor_value: dict[str, Any] | None,
    mask_state: Image.Image | None,
    preserve_classes: list[str],
    dilation: int,
    age: str,
    gender: str,
    background: str,
    prompt_suffix: str,
    canny_low: int,
    canny_high: int,
    control_steps: int,
    control_guidance: float,
    regenerate_strength: float,
    regenerate_guidance: float,
    feather_radius: int,
    edge_shrink: int,
    seed: int,
) -> tuple[dict[str, Any], Image.Image, Image.Image, Image.Image, Image.Image, Image.Image, Image.Image]:
    image = _background_from_editor(editor_value)
    if image is None:
        raise gr.Error("Upload an image first.")
    image = _resize_to_multiple_of_8(image)
    mask = _current_mask(editor_value, mask_state, image.size)
    if np.asarray(mask).max() == 0:
        if not preserve_classes:
            raise gr.Error("Select at least one class to preserve.")
        mask = get_model().smart_mask(image, preserve_classes, dilation)
    seed = int(seed)
    canny, combined, final = get_model().improve(
        image=image,
        preserve_mask=mask,
        age=age,
        gender=gender,
        background=background,
        prompt_suffix=prompt_suffix,
        canny_low=canny_low,
        canny_high=canny_high,
        control_steps=control_steps,
        control_guidance=control_guidance,
        regenerate_strength=regenerate_strength,
        regenerate_guidance=regenerate_guidance,
        feather_radius=feather_radius,
        edge_shrink=edge_shrink,
        seed=seed,
    )
    return _editor_value(image, mask), mask, mask, _overlay_preview(image, mask), canny, combined, final


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Image Quality Improver") as demo:
        gr.Markdown("# Image Quality Improver")
        mask_state = gr.State(None)

        with gr.Row():
            with gr.Column(scale=5):
                editor = gr.ImageEditor(
                    label="Image and preservation mask",
                    type="pil",
                    image_mode="RGBA",
                    brush=gr.Brush(
                        colors=[(MASK_COLOR, EDITOR_MASK_OPACITY)],
                        default_color=(MASK_COLOR, EDITOR_MASK_OPACITY),
                        color_mode="fixed",
                    ),
                    eraser=gr.Eraser(),
                    layers=False,
                    transforms=[],
                    _selectable=True,
                    fixed_canvas=True,
                    canvas_size=EDITOR_CANVAS_SIZE,
                    height=720,
                )
                with gr.Row():
                    smart_mask_btn = gr.Button("Generate Mask", variant="primary")
                clear_mask_btn = gr.Button("Clear Mask")
            with gr.Column(scale=3):
                image_url = gr.Textbox(label="Image URL", placeholder="https://...")
                load_url_btn = gr.Button("Load URL")
                preserve_classes = gr.CheckboxGroup(
                    label="Smart mask preserve classes",
                    choices=list(CLOTHING_LABELS.keys()),
                    value=DEFAULT_PRESERVE_CLASSES,
                )
                dilation = gr.Slider(0, 25, value=2, step=1, label="Smart mask expansion")
                age = gr.Textbox(label="Age", value="Auto")
                gender = gr.Radio(["Auto", "female", "male"], value="Auto", label="Gender")
                background = gr.Textbox(label="Background", value="")
                prompt_suffix = gr.Textbox(label="Extra prompt", value="")

        with gr.Accordion("Generation settings", open=False):
            with gr.Row():
                canny_low = gr.Slider(1, 255, value=100, step=1, label="Canny low")
                canny_high = gr.Slider(1, 255, value=150, step=1, label="Canny high")
                control_steps = gr.Slider(10, 80, value=40, step=1, label="ControlNet steps")
                control_guidance = gr.Slider(1, 15, value=9, step=0.5, label="ControlNet guidance")
            with gr.Row():
                regenerate_strength = gr.Slider(0.0, 0.6, value=0.18, step=0.01, label="Cleanup strength")
                regenerate_guidance = gr.Slider(1, 12, value=6, step=0.5, label="Cleanup guidance")
                feather_radius = gr.Slider(0, 12, value=1, step=1, label="Mask feather")
                edge_shrink = gr.Slider(0, 12, value=3, step=1, label="Mask edge shrink")
                seed = gr.Number(label="Seed (-1 for random)", value=42, precision=0)

        run_btn = gr.Button("Improve Image", variant="primary")

        with gr.Row():
            mask_preview = gr.Image(label="Current preservation mask", type="pil")
            mask_overlay = gr.Image(label="Mask overlay preview", type="pil")
            canny_output = gr.Image(label="Canny control", type="pil")
        with gr.Row():
            combined_output = gr.Image(label="Generated with original clothes restored", type="pil")
            final_output = gr.Image(label="Final image", type="pil")

        load_url_btn.click(load_from_url, inputs=image_url, outputs=[editor, mask_state, mask_overlay, mask_preview])
        smart_mask_btn.click(
            generate_smart_mask,
            inputs=[editor, preserve_classes, dilation],
            outputs=[editor, mask_state, mask_overlay, mask_preview],
        )
        clear_mask_btn.click(clear_mask, inputs=editor, outputs=[editor, mask_state, mask_overlay, mask_preview])
        editor.input(preview_mask, inputs=[editor, mask_state], outputs=[mask_overlay, mask_preview])
        run_btn.click(
            run_improvement,
            inputs=[
                editor,
                mask_state,
                preserve_classes,
                dilation,
                age,
                gender,
                background,
                prompt_suffix,
                canny_low,
                canny_high,
                control_steps,
                control_guidance,
                regenerate_strength,
                regenerate_guidance,
                feather_radius,
                edge_shrink,
                seed,
            ],
            outputs=[editor, mask_state, mask_preview, mask_overlay, canny_output, combined_output, final_output],
        )

    return demo


if __name__ == "__main__":
    build_app().queue(max_size=8).launch(server_name="0.0.0.0", server_port=7861)
