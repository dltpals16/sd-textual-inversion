# Stable Diffusion Textual Inversion

Stable Diffusion의 Textual Inversion을 활용한 커스텀 컨셉 생성 실험.
소량의 이미지(3~5장)로 새로운 컨셉을 학습하여 이미지를 생성합니다.

## Concepts

| 컨셉 | 학습 이미지 | 설명 |
|------|-----------|------|
| **ghibli** | 11장 | 지브리 스타일 이미지 |
| **funny_cat** | 8장 (single + group) | 밈 고양이 이미지 |
| **sailormoon** | 5장 | 세일러문 캐릭터 |

## Files

- `finetuning.ipynb` — Textual Inversion 학습 노트북
- `pytorch_version.ipynb` — PyTorch 환경 확인
- `sd-concept-output/` — 학습된 임베딩 (step별 checkpoint)
- `ghibli/`, `funny_cat/`, `sailormoon/` — 학습용 이미지

## Method

Textual Inversion은 기존 Stable Diffusion 모델의 가중치를 변경하지 않고, 텍스트 인코더의 토큰 임베딩 공간에 새로운 "pseudo-word"를 학습합니다.

```
학습 이미지 (3~5장) → Textual Inversion → 새로운 토큰 임베딩 (learned_embeds.bin)
프롬프트: "a photo in the style of <ghibli-style>" → Stable Diffusion → 생성 이미지
```

## Usage

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
pipe.load_textual_inversion("sd-concept-output/learned_embeds.bin")

image = pipe("a cat in the style of <ghibli-style>").images[0]
```
