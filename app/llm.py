"""Local language model for the support assistant: Qwen 2.5 (0.5 billion parameters) on CPU,
with a deterministic stub as a fallback (set the environment variable USE_STUB=1 to force the stub).
Answers are cached in logs/llm_cache.json (ignored by git) so that reruns are fast; the cache key contains the
model name, the length limit and the full prompt, and decoding is greedy, so a cache hit equals a recomputation."""
import hashlib
import json
import os

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_PATH = "logs/llm_cache.json"
_STATE = {"tok": None, "model": None, "mode": None}
_CACHE = {"data": None}


def llm_mode():
    """Returns 'model' when the local model is loaded and 'stub' when the deterministic stub is used."""
    if os.environ.get("USE_STUB") == "1":
        _STATE["mode"] = "stub"
    if _STATE["mode"] is None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(MODEL_NAME)
            try:
                model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
            except TypeError:                                   # older transformers versions
                model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
            model.eval()
            _STATE.update(tok=tok, model=model, mode="model")
        except Exception as exc:                                # no network, not enough memory, and so on
            print(f"WARNING: the local model could not be loaded ({type(exc).__name__}: {exc}); using the stub")
            _STATE["mode"] = "stub"
    return _STATE["mode"]


def _cache():
    if _CACHE["data"] is None:
        try:
            with open(CACHE_PATH, encoding="utf-8") as f:
                _CACHE["data"] = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            _CACHE["data"] = {}
    return _CACHE["data"]


def generate(prompt, max_new_tokens=32):
    """Deterministic greedy decoding of one user message (do_sample=False). Needs llm_mode() == 'model'."""
    key = hashlib.sha256(f"{MODEL_NAME}|{max_new_tokens}|{prompt}".encode("utf-8")).hexdigest()
    cache = _cache()
    if key in cache:
        return cache[key]
    import torch
    tok, model = _STATE["tok"], _STATE["model"]
    messages = [{"role": "user", "content": prompt}]
    # return_dict=True: in transformers 5.x apply_chat_template returns a BatchEncoding, passed to generate as **inputs
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    cache[key] = text
    os.makedirs("logs", exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    return text