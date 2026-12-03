import gradio as gr

from src.system import RAGSystem
from src.index_bootstrap import ensure_index

print("chunks in the index:", ensure_index())

# public mode: a visitor must paste a key, and the server's own key is never used
system = RAGSystem(allow_server_key=False, require_key=True)

INTRO = """
# Semantic cache and cost-aware router for RAG

Ask a question about 15 machine-learning papers (Transformer, BERT, RoBERTa, BART, T5, GPT-3,
scaling laws, InstructGPT, chain-of-thought, LoRA, RAG, DPR, Sentence-BERT, FrugalGPT, RouteLLM).

**Try this:** ask a question, then ask it again in different words, then change one key word
("reduce" to "increase"). Watch the trace: the reworded question is answered from the cache, and
the one-word change is not.

**Your key.** Paste your own free Groq API key (console.groq.com). It is used only to call Groq for
your own questions, it is not stored or logged by this app, and the demo does nothing without it.
Use a key you can revoke. This is a research demo: answers can be wrong, and the cache is shared
between visitors (fine for public papers).
"""

EXAMPLES = [
    "How does LoRA reduce the number of trainable parameters?",
    "In what way does LoRA cut the number of trainable parameters?",
    "How does LoRA increase the number of trainable parameters?",
    "What does RoBERTa change about BERT's training procedure?",
    "What is the best pizza recipe?",
]

ROUTE_LABELS = {
    "cache_exact": "Cache, exact match",
    "cache_semantic": "Cache, similar question",
    "skipped": "Skipped, no model call (looks off-topic)",
    "model": "Small model, with the top 10 retrieved passages",
    "needs_key": "Waiting for your API key",
    "error": "Error",
}


def fresh_session():
    return {"queries": 0, "no_model": 0, "model_calls": 0, "spent": 0.0, "saved": 0.0}


def format_trace(r):
    route = r["route"] or r["status"]
    lines = [f"**Route:** {ROUTE_LABELS.get(route, route)}", r["message"]]
    if r["matched_question"]:
        lines.append(f"Matched the earlier question: *{r['matched_question']}*")
        if r["similarity"] is not None:
            lines.append(f"Embedding similarity {r['similarity']:.3f}"
                         + (f", cross-encoder check {r['verifier_score']:.3f}"
                            if r["verifier_score"] is not None else ""))
    if r["top_similarity"] is not None:
        lines.append(f"Best retrieved passage similarity {r['top_similarity']:.2f} "
                     f"(skip bar {system.skip_bar:.2f})")
    if route == "model":
        lines.append(f"{r['input_tokens']} tokens in, {r['output_tokens']} out, "
                     f"cost ${r['cost_usd']:.6f} (assumed list price)")
    if r["saved_cost_usd"]:
        lines.append(f"Saved about ${r['saved_cost_usd']:.6f} by not calling the model")
    if r["status"] == "ok":
        lines.append(f"Latency {r['latency_ms']:.0f} ms "
                     f"(retrieval {r['retrieval_ms']:.0f} ms, model {r['generation_ms']:.0f} ms)")
    return "\n\n".join(x for x in lines if x)


def format_snippets(r):
    parts = []
    for i, c in enumerate(r["chunks"], start=1):
        parts.append(f"[{i}] {c['source']}, page {c['page']} (similarity {c['similarity']:.2f})\n{c['text']}")
    return "\n\n".join(parts)


def format_stats(s):
    return (f"**This session:** {s['queries']} questions, {s['no_model']} answered without a model call, "
            f"{s['model_calls']} model calls, spent ${s['spent']:.6f}, saved about ${s['saved']:.6f}")


def ask(question, api_key, session):
    session = dict(session or fresh_session())
    key = (api_key or "").strip()
    r = system.query(question, api_key=key or None)

    if r["status"] == "ok":
        session["queries"] += 1
        if r["route"] == "model":
            session["model_calls"] += 1
            session["spent"] += r["cost_usd"]
        else:
            session["no_model"] += 1
            session["saved"] += r["saved_cost_usd"]

    answer = r["answer"] if r["status"] == "ok" else f"**{r['message']}**"
    return answer, format_trace(r), format_snippets(r), format_stats(session), session


LATEX = [
    {"left": "\\(", "right": "\\)", "display": False},
    {"left": "\\[", "right": "\\]", "display": True},
    {"left": "$$", "right": "$$", "display": True},
]

with gr.Blocks(title="Semantic cache and router for RAG", analytics_enabled=False) as demo:
    gr.Markdown(INTRO)
    api_key = gr.Textbox(label="Your Groq API key", type="password", placeholder="gsk_...")
    question = gr.Textbox(label="Your question", lines=2, placeholder="Ask about the papers")
    ask_btn = gr.Button("Ask", variant="primary")
    gr.Examples(examples=EXAMPLES, inputs=question, label="Examples")

    gr.Markdown("### Answer")
    answer = gr.Markdown(latex_delimiters=LATEX)
    gr.Markdown("### How it was answered")
    trace = gr.Markdown()
    with gr.Accordion("Retrieved passages", open=False):
        snippets = gr.Textbox(lines=12, interactive=False, show_label=False)
    stats = gr.Markdown()
    session = gr.State(fresh_session())

    outputs = [answer, trace, snippets, stats, session]
    ask_btn.click(ask, [question, api_key, session], outputs, concurrency_limit=4)
    question.submit(ask, [question, api_key, session], outputs, concurrency_limit=4)

if __name__ == "__main__":
    demo.queue().launch()
