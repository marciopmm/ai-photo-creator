#!/usr/bin/env python3
"""
AI Personalizador de Fotos (5 → 30 imagens profissionais) — PhotoMaker SDXL

Visão geral
-----------
• Lê 5 fotos caseiras de uma pasta de entrada.
• Usa **PhotoMaker SDXL** (adapter oficial TencentARC) para preservar a identidade sem treinar DreamBooth/LoRA.
• Gera 30 fotos "profissionais" com prompts pré-definidos.
• Salva tudo numa subpasta com timestamp dentro da pasta de origem, no formato: YYYY-MM-DD HH-mm.

Requisitos (pip)
----------------
# GPU CUDA recomendada (funciona em CPU, porém mais lento)
pip install -U "diffusers>=0.28.0" transformers accelerate safetensors pillow numpy torch torchvision
# Se não tiver CUDA, instale torch CPU (sem index-url)

Uso
---
python make_pro_photos.py \
  --input_dir "/caminho/para/minhas_fotos" \
  --seed 12345 \
  --num_images 30

A pasta de saída será criada dentro de --input_dir com nome no formato "YYYY-MM-DD HH-mm".

"""
import argparse
from pathlib import Path
from datetime import datetime
import math
from typing import List, Tuple

import numpy as np
from PIL import Image

import torch
from huggingface_hub import hf_hub_download, list_repo_files
from diffusers import EulerDiscreteScheduler
import os, re, torch
from photomaker import PhotoMakerStableDiffusionXLPipeline
# --- InsightFace: embedding facial para PhotoMaker V2 ---
import insightface

_INSIGHT_APP = None
def _get_insight_app():
    global _INSIGHT_APP
    if _INSIGHT_APP is None:
        # usa GPU se houver; senão, CPU
        ctx_id = 0 if torch.cuda.is_available() else -1
        _INSIGHT_APP = insightface.app.FaceAnalysis(name="buffalo_l")
        _INSIGHT_APP.prepare(ctx_id=ctx_id)
    return _INSIGHT_APP

def compute_id_embeds(img_pil: Image.Image, device: str) -> torch.Tensor:
    """
    Recebe uma imagem PIL, pega a MAIOR face, e retorna um tensor (1, 512) float32 normalizado.
    """
    app = _get_insight_app()
    # InsightFace espera BGR (uint8)
    arr = np.array(img_pil.convert("RGB"))[:, :, ::-1]
    faces = app.get(arr)
    if not faces:
        raise RuntimeError("Nenhuma face detectada para gerar id_embeds.")
    # pega a maior face
    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
    emb = face.normed_embedding  # já normalizado L2 (len=512)
    emb_t = torch.tensor(emb, dtype=torch.float32, device=device).unsqueeze(0)  # (1,512)
    return emb_t


# -----------------------------
# Prompts profissionais (30)
# -----------------------------
PROMPTS = [
    "a professional studio headshot, soft key light, rim light, 85mm lens, f/2, high detail skin, clean background",
    "editorial portrait for magazine cover, dramatic lighting, subtle color grading, shallow depth of field, 50mm",
    "business portrait, neutral gray backdrop, confident pose, corporate style, studio lighting setup",
    "creative portrait with colored gels, cyan and magenta lights, contemporary look, 35mm",
    "cinematic portrait outdoors at golden hour, natural flare, bokeh background, 85mm",
    "black and white fine art portrait, high contrast, studio, Rembrandt lighting",
    "environmental portrait in modern office, natural window light, authentic expression",
    "portrait with softbox and reflector, smooth skin tones, editorial grade",
    "high-fashion portrait, minimalistic set, Vogue style, studio strobe",
    "portrait with blurred city lights, nighttime bokeh, shallow depth of field",
    "portrait with classic three-point lighting, neutral background, professional retouch look",
    "portrait with moody chiaroscuro lighting, deep shadows, dramatic",
    "portrait with soft daylight near window, lifestyle, natural expression",
    "portrait with pastel paper backdrop, soft tones, airy aesthetic",
    "portrait with subtle beauty dish lighting, clean and crisp",
    "portrait with bookcase background, intellectual vibe, shallow DOF",
    "portrait on seamless white background, high key, commercial look",
    "portrait with textured dark backdrop, painterly mood",
    "portrait in modern coworking space, candid yet professional",
    "portrait with gentle hair light, balanced exposure, studio",
    "portrait with soft cinematic teal and orange grade, editorial",
    "portrait with warm tungsten indoors, cozy atmosphere",
    "portrait wide-angle environmental, creative composition, 24mm",
    "portrait with classic film look, grain subtle, color negative feel",
    "portrait with contemporary art gallery background, refined",
    "portrait with greenery background, soft dappled light, outdoors",
    "portrait with symmetrical composition, centered framing, studio",
    "portrait with light falloff, dramatic gradient backdrop",
    "portrait with shallow DOF and catchlights, studio octabox",
    "portrait with monochrome seamless paper, modern minimal"
]

NEGATIVE = (
    "low quality, bad anatomy, extra limbs, deformed face, blurry, artifacts, watermark, text, logo, "
    "oversharpen, oversaturated, cartoon, anime"
)

# -----------------------------
# Utilitários
# -----------------------------

def timestamp_folder(root: Path) -> Path:
    ts = datetime.now().strftime("%Y-%m-%d %H-%M")
    out = root / ts
    out.mkdir(parents=True, exist_ok=True)
    return out


def read_first_n_images(folder: Path, n: int = 5) -> List[Image.Image]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    images: List[Image.Image] = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in exts:
            try:
                img = Image.open(p).convert("RGB")
                images.append(img)
                if len(images) >= n:
                    break
            except Exception:
                pass
    return images


def center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))

def _resolve_photomaker_weight():
    # 1) tente V2 (casa com seu pipeline atual)
    repo_v2 = "TencentARC/PhotoMaker-V2"
    try:
        files_v2 = list_repo_files(repo_v2)
        for name in ("photomaker-v2.bin", "photomaker-v2.safetensors"):
            if name in files_v2:
                path = hf_hub_download(repo_id=repo_v2, filename=name, repo_type="model",
                                       cache_dir="E:/hf-cache")  # mude o cache se quiser
                return path
    except Exception:
        pass

    # 2) fallback: V1 (se você futuramente forçar o pipeline V1)
    repo_v1 = "TencentARC/PhotoMaker"
    files_v1 = list_repo_files(repo_v1)
    for name in ("photomaker-v1.bin", "photomaker-v1.safetensors"):
        if name in files_v1:
            path = hf_hub_download(repo_id=repo_v1, filename=name, repo_type="model",
                                   cache_dir="E:/hf-cache")
            return path

    raise FileNotFoundError("Não encontrei pesos do PhotoMaker V2 nem V1 no Hugging Face.")


# -----------------------------
# Pipeline PhotoMaker SDXL
# -----------------------------

def load_pipeline_photomaker(device: str = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    pipe = PhotoMakerStableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        use_safetensors=True,
        variant="fp16" if device == "cuda" else None,
    ).to(device)

    # 1) Descobrir automaticamente o nome do arquivo no repo
    repo_id = "TencentARC/PhotoMaker"
    files = list_repo_files(repo_id)
    # candidatos por ordem de preferência
    candidates = [
        "photomaker-v1.bin",
        "photomaker-v1.safetensors",
        "sdxl_models/photomaker-v1.bin",
        "sdxl_models/photomaker-v1.safetensors",
        "models/photomaker-v1.bin",
        "models/photomaker-v1.safetensors",
    ]
    weight_in_repo = None
    for c in candidates:
        if c in files:
            weight_in_repo = c
            break
    if weight_in_repo is None:
        # fallback: tentar achar algo que pareça com photomaker-v1.*
        for f in files:
            if re.search(r"photomaker[-_]?v1\.(safetensors|bin)$", f):
                weight_in_repo = f
                break
    if weight_in_repo is None:
        raise FileNotFoundError("Não encontrei 'photomaker-v1.(bin|safetensors)' no repo TencentARC/PhotoMaker. Verifique acesso/termos no HF.")

    # 2) Baixar o arquivo encontrado (retorna caminho local no cache)
    local_path = _resolve_photomaker_weight()
    local_dir = os.path.dirname(local_path)
    local_name = os.path.basename(local_path)

    # 3) Carregar o adapter a partir do caminho local (sem subpastas engessadas)
    # 1º argumento POSICIONAL = caminho local do modelo
    pipe.load_photomaker_adapter(
        local_dir,          # <- posicional
        subfolder="",
        weight_name=local_name
    )

    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    try:
        pipe.set_adapter_strength(0.8)
    except Exception:
        pass
    try:
        pipe.fuse_lora()
    except Exception:
        pass

    return pipe, device

def generate_with_photomaker(
    pipe: PhotoMakerStableDiffusionXLPipeline,
    device: str,
    ref_images: List[Image.Image],
    prompts: List[str],
    negative_prompt: str,
    seed: int | None = None,
    steps: int = 30,
    guidance: float = 5.5,
    height: int = 1024,
    width: int = 768,
) -> List[Tuple[str, Image.Image]]:

    generator = torch.Generator(device=device).manual_seed(int(seed)) if seed is not None else None

    # 1) Use exatamente UMA imagem de referência
    ref_img = center_crop_square(ref_images[0].convert("RGB"))
    ref_imgs = [ref_img]

    # 2) Compute id_embeds (InsightFace) — obrigatório nesta V2
    id_embeds = compute_id_embeds(ref_img, device=device)  # (1,512) float32

    # 3) Garantir exatamente 1 'img' no prompt
    def with_single_img_token(p: str) -> str:
        # remove ocorrências já existentes e adiciona UMA no fim
        p_clean = p.replace(" img", "")
        return p_clean + " img"

    results = []
    for p in prompts:
        p2 = with_single_img_token(p)
        out = pipe(
            prompt=p2,                         # prompt com 1 'img'
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance,
            height=height,
            width=width,
            input_id_images=ref_imgs,         # passa a imagem
            id_embeds=id_embeds,              # e também o embedding
            generator=generator,
        )
        results.append((p2, out.images[0]))
    return results


# -----------------------------
# Main
# -----------------------------

def main():
    import argparse

    ap = argparse.ArgumentParser(description="Gera 30 fotos profissionais a partir de 5 fotos caseiras (PhotoMaker SDXL)")
    ap.add_argument("--input_dir", required=True, help="Pasta que contém as 5 fotos")
    ap.add_argument("--num_images", type=int, default=30, help="Quantidade de imagens a gerar")
    ap.add_argument("--seed", type=int, default=None, help="Seed RNG para reprodutibilidade")
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.5)
    args = ap.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    if not input_dir.exists():
        raise FileNotFoundError(f"Pasta não encontrada: {input_dir}")

    # 1) Ler 5 imagens
    refs = read_first_n_images(input_dir, 5)
    if len(refs) < 1:
        raise RuntimeError("Nenhuma imagem válida encontrada na pasta de entrada.")

    # 2) Saída com timestamp dentro da pasta original
    out_dir = timestamp_folder(input_dir)

    # 3) Carregar pipeline PhotoMaker SDXL
    pipe, device = load_pipeline_photomaker()

    # 4) Selecionar prompts
    prompts = PROMPTS[: args.num_images] if args.num_images <= len(PROMPTS) else (PROMPTS * math.ceil(args.num_images / len(PROMPTS)))[: args.num_images]

    # 5) Gerar
    results = generate_with_photomaker(
        pipe=pipe,
        device=device,
        ref_images=refs,
        prompts=prompts,
        negative_prompt=NEGATIVE,
        seed=args.seed,
        steps=args.steps,
        guidance=args.guidance,
        height=args.height,
        width=args.width,
    )

    # 6) Salvar
    for idx, (prompt, img) in enumerate(results, start=1):
        fname = f"{idx:02d} - professional-portrait-{idx:02d}.png"
        img.save(out_dir / fname)

    # 7) Extra: salvar um .txt com os prompts usados
    with open(out_dir / "_prompts.txt", "w", encoding="utf-8") as f:
        for i, p in enumerate(prompts, start=1):
            f.write(f"{i:02d}. {p}\n")

    print(f"✅ Gerado com sucesso: {len(results)} imagens em '{out_dir}'")


if __name__ == "__main__":
    main()
