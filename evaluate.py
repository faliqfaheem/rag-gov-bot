"""Step 5: score the bot on the frozen test set in eval/test_questions.csv.

Metrics
  retrieval_hit_rate  the expected file is among the retrieved chunks (in-scope questions)
  answer_correctness  an AI judge says the answer has the reference's key facts
  faithfulness        an AI judge says every claim is backed by the retrieved chunks
  correct_refusals    out-of-scope questions answered with "I don't know"
  wrong_refusals      in-scope questions wrongly refused

Usage:
  python evaluate.py --label "baseline"          full run with the AI and AI judge
  python evaluate.py --retrieval-only            retrieval and threshold only, no AI
  python evaluate.py --summarize eval/results/X.csv   re-score after grading by hand
"""
import argparse
import datetime
import pathlib

import pandas as pd

import config
import rag

# The small local model said NO to everything with a bare prompt, so the judge
# prompts spell out what counts as correct. Check ~10 verdicts by hand per run.
JUDGE_CORRECT = """You are grading a chatbot. Compare the bot answer with the reference answer.
The bot answer is correct if it states the key facts of the reference. Extra details, citations like [1] and different wording or language are fine.
It is incorrect if it contradicts the reference or misses its main fact.

Question: {question}
Reference answer: {ref}
Bot answer: {ans}

Is the bot answer correct? Reply with one word: YES or NO."""

JUDGE_FAITHFUL = """You are checking a chatbot for made-up facts.

Sources:
{sources}

Bot answer: {ans}

Is every fact in the bot answer (numbers, dates, names, steps) found in the sources? Citations like [1] can be ignored.
Reply with one word: YES or NO."""


def yes(verdict):
    return verdict.strip().upper().startswith("YES")


def score_row(q_type, expected_source, retrieved_files, refused, correct):
    in_scope = q_type != "out_of_scope"
    expected = expected_source.split("|")  # any language version of the page counts
    return {
        "type": q_type,
        "hit": any(f in retrieved_files for f in expected) if in_scope else None,
        "hit_at_1": (bool(retrieved_files) and retrieved_files[0] in expected) if in_scope else None,
        "refused": refused,
        "correct": correct if in_scope else None,
    }


def _graded(row, key="correct"):
    """A hand grade (e.g. correct_human) wins over the AI judge when present."""
    human = row.get(f"{key}_human")
    if human is not None and human == human:  # not None / NaN
        return str(human).strip().lower() in {"1", "1.0", "true", "yes", "y"}
    return bool(row.get(key)) if row.get(key) == row.get(key) else False


def summarize(rows):
    df = pd.DataFrame(rows)
    ins = df[df["type"] != "out_of_scope"]
    out = df[df["type"] == "out_of_scope"]
    s = {
        "retrieval_hit_rate": ins["hit"].astype(bool).mean(),
        "answer_correctness": ins.apply(_graded, axis=1).mean(),
        "correct_refusals": out["refused"].astype(bool).mean(),
        "wrong_refusals": ins["refused"].astype(bool).mean(),
    }
    if "hit_at_1" in ins:
        s["top1_hit_rate"] = ins["hit_at_1"].astype(bool).mean()
    answered = ins[~ins["refused"].astype(bool)]
    if "faithful" in answered and len(answered):
        s["faithfulness"] = answered.apply(_graded, axis=1, key="faithful").mean()
    return s


def report(res, label, retrieval_only=False):
    s = summarize(res.to_dict("records"))
    if retrieval_only:  # nothing was answered, so these would read as 0%
        s.pop("answer_correctness", None)
        s.pop("faithfulness", None)
    print(f"\n== {label} ==")
    for k, v in s.items():
        print(f"{k:20} {v:.0%}")
    return s


def run(label, retrieval_only=False, judge=True):
    """retrieval_only skips the AI: refusals come from the similarity threshold
    alone, so retrieval settings can be compared in seconds."""
    df = pd.read_csv("eval/test_questions.csv").fillna("")
    rows = []
    for i, q in enumerate(df.itertuples(), 1):
        if retrieval_only:
            hits = rag.retrieve(q.question)
            r = {"hits": hits, "refused": rag.top_similarity(hits) < config.MIN_SIMILARITY, "answer": ""}
        else:
            r = rag.answer(q.question)
        files = [h["meta"]["file"] for h in r["hits"]]
        correct = faithful = None
        if judge and not retrieval_only and q.type != "out_of_scope" and not r["refused"]:
            correct = yes(rag.call_llm(JUDGE_CORRECT.format(question=q.question, ref=q.reference_answer,
                                                            ans=r["answer"])))
            sources = "\n\n".join(h["text"] for h in r["hits"])
            faithful = yes(rag.call_llm(JUDGE_FAITHFUL.format(sources=sources, ans=r["answer"])))
        row = score_row(q.type, q.expected_source, files, r["refused"], correct)
        row.update({"question": q.question, "expected_source": q.expected_source,
                    "retrieved": " ".join(files), "top_similarity": round(rag.top_similarity(r["hits"]), 4),
                    "faithful": faithful, "answer": r["answer"],
                    "correct_human": None, "faithful_human": None})
        rows.append(row)
        if not retrieval_only:
            print(f"{i:2d}/{len(df)} {q.type:12} hit={row['hit']} refused={row['refused']} correct={correct}")

    res = pd.DataFrame(rows)
    s = report(res, label, retrieval_only)
    print("\nBy question type:")
    print(res.groupby("type")[["hit", "hit_at_1", "refused"]].agg(lambda c: c.astype(bool).mean()).round(2))

    pathlib.Path("eval/results").mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    tag = f"chunk{config.CHUNK_SIZE}_k{config.TOP_K}{'_hybrid' if config.HYBRID else ''}"
    name = f"eval/results/{stamp}_{tag}{'_retrieval' if retrieval_only else ''}.csv"
    res.to_csv(name, index=False)
    print(f"\nSaved {name}  (fill correct_human / faithful_human by hand, then --summarize it)")
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="run")
    p.add_argument("--retrieval-only", action="store_true", help="skip the AI; fast retrieval comparison")
    p.add_argument("--no-judge", action="store_true", help="skip the AI judge (grade by hand instead)")
    p.add_argument("--summarize", metavar="CSV", help="re-score a saved (hand-graded) results file")
    a = p.parse_args()
    if a.summarize:
        report(pd.read_csv(a.summarize), a.summarize)
    else:
        run(a.label, a.retrieval_only, judge=not a.no_judge)
