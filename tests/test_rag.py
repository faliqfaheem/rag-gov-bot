import rag


def hit(sim, title, url, text="some text"):
    return {"text": text, "similarity": sim,
            "meta": {"title": title, "source_url": url, "file": "000.md"}}


HITS = [
    hit(0.91, "Renewing Driving Licenses", "https://gov.example/renew"),
    hit(0.88, "Types of Driving Licenses", "https://gov.example/types"),
    hit(0.85, "KEJARA", "https://gov.example/kejara"),
]


def never_called(prompt):
    raise AssertionError("the AI must not be called")


def test_weak_match_is_refused_without_calling_the_ai():
    weak = [hit(0.50, "Unrelated", "https://gov.example/x")]
    r = rag.answer("What is the best phone to buy?", retrieve=lambda q: weak, llm=never_called)
    assert r["refused"] is True
    assert r["answer"].startswith("I don't know")
    assert r["sources"] == []


def test_citations_become_real_links_and_invented_numbers_are_dropped():
    reply = "Renew online via MyJPJ [1]. Demerit points matter [3]. Also see [7]."
    r = rag.answer("How do I renew?", retrieve=lambda q: HITS, llm=lambda p: reply)
    assert r["refused"] is False
    assert r["sources"] == [
        {"n": 1, "title": "Renewing Driving Licenses", "url": "https://gov.example/renew"},
        {"n": 3, "title": "KEJARA", "url": "https://gov.example/kejara"},
    ]


def test_prompt_contains_numbered_sources_and_the_question():
    seen = {}
    rag.answer("Boleh saya renew lesen?", retrieve=lambda q: HITS,
               llm=lambda p: seen.setdefault("prompt", p) and "ok [1]")
    assert "[1] some text" in seen["prompt"] and "[3] some text" in seen["prompt"]
    assert "Question: Boleh saya renew lesen?" in seen["prompt"]


def test_ai_saying_it_does_not_know_counts_as_a_refusal():
    r = rag.answer("Obscure question", retrieve=lambda q: HITS, llm=lambda p: "I don't know.")
    assert r["refused"] is True
    assert r["sources"] == []


def test_grouped_citations_like_1_comma_2_are_all_linked():
    r = rag.answer("q", retrieve=lambda q: HITS, llm=lambda p: "Renew online [1, 2].")
    assert [s["n"] for s in r["sources"]] == [1, 2]


def test_curly_apostrophe_refusal_is_still_a_refusal():
    r = rag.answer("q", retrieve=lambda q: HITS, llm=lambda p: "I don’t know.")
    assert r["refused"] is True


class Busy(Exception):
    code = 503


def test_busy_model_falls_back_to_the_next_one():
    tried = []

    def call(model):
        tried.append(model)
        if model == "flash":
            raise Busy()
        return f"answer from {model}"

    assert rag.with_fallback(["flash", "flash-lite"], call, sleep=lambda s: None) == "answer from flash-lite"
    assert tried == ["flash", "flash", "flash-lite"]  # one retry before moving on


def test_other_errors_are_not_retried():
    class BadKey(Exception):
        code = 400

    def call(model):
        raise BadKey()

    try:
        rag.with_fallback(["flash", "flash-lite"], call, sleep=lambda s: None)
    except BadKey:
        pass
    else:
        raise AssertionError("a bad request should fail straight away")
