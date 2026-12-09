# Ailen Weights Directory

Крупные веса (`.onnx` и `.pt`) исключены из Git-репозитория (см. `.gitignore`) и опубликованы на **Hugging Face Hub**: https://huggingface.co/mavrodikom/ailen (см. карточку модели в `../HF_MODEL_CARD.md`).

Локально сюда сохраняются чекпоинты из `python/train.py` и `python/export_onnx.py`.

Рекомендуемый флагманский вес для игры:
- `ailen-medium-v1.3-fp16.onnx` (`10.5M` параметров, смешанный FP16/FP32 без переполнения, `Top-1: 90.0% / Top-3: 98.0%`).
