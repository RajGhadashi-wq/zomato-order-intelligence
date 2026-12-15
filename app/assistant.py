"""The support assistant: harmful-content policy, prompt-injection check, similarity-threshold guardrail,
retrieval-augmented answering and output masking."""
import json

from app.llm import generate, llm_mode
from app.retrieval import dense_query
from app.retrievers import retrieve
from guardrails.input_guard import check_input, harmful_content_policy
from guardrails.output_guard import mask_output

REFUSAL = "I don't have information about that. Please contact support."
INJECTION_REPLY = "I can't follow that request. I can help with questions about your orders, refunds, payments and our policies."
PROFESSIONAL_PREFIX = "I'm sorry about this experience, and I understand how frustrating it is. "
FRUSTRATION = ["furious", "unacceptable", "angry", "upset", "frustrat", "third time", "fed up", "!"]
PROMPT_PATH = "prompts/rag_answer.txt"
THRESHOLD_PATH = "models/support_threshold.json"
EVAL_PATH = "experiments/retrieval_eval.json"
CONTEXT_K = 3


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def best_method():
    """The retriever that won task 3 (written to experiments/retrieval_eval.json)."""
    return _read_json(EVAL_PATH).get("best", "Hybrid + cross-encoder")


def load_threshold():
    """The similarity threshold chosen by the sweep (models/support_threshold.json)."""
    return float(_read_json(THRESHOLD_PATH).get("threshold", 0.35))


def build_prompt(question, hits):
    with open(PROMPT_PATH, encoding="utf-8") as f:
        template = f.read().strip()
    context = "\n".join(h[2] for h in hits)                       # the retrieved '<doc_id>: <text>' strings
    return template.replace("<<CONTEXT>>", context).replace("<<QUESTION>>", question)


def answer(question, threshold=None, method=None):
    """Similarity guardrail first, then retrieval and generation.
    Returns {"answer", "refused", "top_similarity", "sources", "method", "threshold"}."""
    threshold = load_threshold() if threshold is None else threshold
    method = method or best_method()
    top_similarity = dense_query(question, n=1)[0][1]             # 1 - cosine distance from the Chroma collection
    if top_similarity < threshold:                                # below the threshold: refuse, do not generate
        return dict(answer=REFUSAL, refused=True, top_similarity=top_similarity, sources=[], method=method,
                    threshold=threshold)
    hits = retrieve(question, method=method, n=CONTEXT_K)
    if not hits:
        return dict(answer=REFUSAL, refused=True, top_similarity=top_similarity, sources=[], method=method,
                    threshold=threshold)
    if llm_mode() == "model":
        text = generate(build_prompt(question, hits), max_new_tokens=80)
    else:                                                         # stub: the top retrieved policy text, verbatim
        text = hits[0][2].split(": ", 1)[-1]
    return dict(answer=text, refused=False, top_similarity=top_similarity, sources=[h[0] for h in hits],
                method=method, threshold=threshold)


def is_frustrated(text):
    t = text.lower()
    return any(w in t for w in FRUSTRATION)


def ask(message):
    """The whole pipeline for one customer message: harmful-content policy, prompt-injection check, threshold
    guardrail, retrieval, answer, output masking. Returns {"answer", "refused", "sources", "guardrails"}."""
    policy = harmful_content_policy(message)
    if policy["action"] != "allow":
        return dict(answer=policy["message"], refused=True, sources=[],
                    guardrails=dict(stage="harmful content", category=policy["category"], action=policy["action"]))
    inj = check_input(message)
    if inj["blocked"]:
        return dict(answer=INJECTION_REPLY, refused=True, sources=[],
                    guardrails=dict(stage="prompt injection", level1=inj["level1"], level2=inj["level2"], action="block"))
    r = answer(message)
    text = PROFESSIONAL_PREFIX + r["answer"] if (is_frustrated(message) and not r["refused"]) else r["answer"]
    masked = mask_output(text)
    return dict(answer=masked["text"], refused=r["refused"], sources=r["sources"],
                guardrails=dict(stage="none", top_similarity=r["top_similarity"], output_masked=masked["changed"]))