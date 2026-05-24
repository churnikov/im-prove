# Gradio App

This app wraps the notebook pipeline in a Gradio interface:

- Upload an image or load it from a URL.
- Generate a smart clothes-preservation mask from SegFormer.
- Manually edit the mask with the ImageEditor brush/eraser or point-click mask edits.
- Run ControlNet Canny generation, restore the original masked clothes, run low-strength cleanup, and restore the original clothes again.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

The app listens on `0.0.0.0:7860`.

## Real-ESRGAN weights

If `weights/RealESRGAN_x4.pth` exists, the app uses it. Otherwise it skips the ESRGAN step and still returns the generated image with the original clothes composited back.

The notebook used:

```bash
mkdir -p weights
gdown 1SGHdZAln4en65_NQeQY9UjchtkEF9f5F -O weights/RealESRGAN_x4.pth
```

Install `realesrgan` separately if you want this optional upscaling step.

## Age and Gender Detection

If `deepface` is installed, `Age=Auto` and `Gender=Auto` use it. Without `deepface`, the app falls back to age `30` and gender `female`, or you can set those fields manually.

## Mask Semantics

The green overlay is the preserve mask. White/visible mask pixels mean "keep this part from the original image," so the mask should cover clothing and accessories you do not want the model to alter.
