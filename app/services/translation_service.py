import os

from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

# Public model — no Hugging Face gate. For IndicTrans2 or other gated models,
# request access on the model page, set HF_TOKEN, and swap implementation / model id.
_MODEL_NAME = os.environ.get("TRANSLATION_MODEL", "facebook/m2m100_418M")
_HF_TOKEN = os.environ.get("HF_TOKEN")

_tokenizer = M2M100Tokenizer.from_pretrained(_MODEL_NAME, token=_HF_TOKEN or None)
_model = M2M100ForConditionalGeneration.from_pretrained(_MODEL_NAME, token=_HF_TOKEN or None)
_model.to("cpu")
_model.eval()


def translate_text(text: str, target_lang: str) -> str:
    """Translate English text. ``target_lang`` is an ISO 639-1 code (e.g. hi, ta, kn)."""
    tgt = target_lang.strip().lower()
    if tgt not in _tokenizer.lang_code_to_id:
        raise ValueError(
            f"Unsupported target language {target_lang!r}. "
            "Use an ISO 639-1 code supported by facebook/m2m100_418M "
            "(e.g. hi, ta, kn, ml, mr, gu, bn, pa, or, ur, fr, de)."
        )

    _tokenizer.src_lang = "en"
    inputs = _tokenizer(text, return_tensors="pt")
    outputs = _model.generate(
        **inputs,
        forced_bos_token_id=_tokenizer.get_lang_id(tgt),
        max_new_tokens=256,
    )
    return _tokenizer.decode(outputs[0], skip_special_tokens=True)
