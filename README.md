# Malaysian gov services help bot

A chatbot that answers questions about **JPJ, LHDN, KWSP and JPN** services using only official government pages. Every answer cites its source, and when the documents don't cover a question it says "I don't know" instead of guessing. Works in English and Bahasa Melayu.

**Live demo:** _not deployed yet (see [Deploy](#deploy-online-with-gemini))_ · **Demo video:** _to record_

<!-- Screenshot: add docs/screenshot.png after the first deploy -->

## The problem

Rules for renewing a licence, filing tax or withdrawing EPF are spread across four agency websites, in two languages, often inside long FAQ accordions. General chatbots answer confidently but can be out of date or simply wrong, and they rarely show where an answer came from.

## How it works

```mermaid
flowchart LR
  subgraph once["Runs once (ingestion)"]
    A[data/sources.csv<br/>43 official pages x EN/MS] --> B[collect.py<br/>download + clean<br/>Q/A pairs kept together]
    B --> C[ingest.py<br/>1500-char chunks<br/>multilingual-e5-small]
    C --> D[(Chroma<br/>302 chunks)]
  end
  subgraph each["Per question"]
    Q[Question] --> E[rag.py: embed with 'query:' prefix<br/>top-5 chunks]
    D --> E
    E -->|best similarity < 0.80| R[I don't know<br/>no AI call]
    E -->|good match| F[LLM answers from<br/>numbered sources only]
    F --> G[Code turns 1, 2 into<br/>real source links]
  end
```

Three safeguards against made-up answers:

1. **Relevance threshold.** If the best chunk is a weak match, the bot refuses without calling the AI.
2. **Strict prompt.** The AI may use only the numbered sources and must cite them.
3. **Code-built citations.** The AI writes `[1]`; the code maps it to the stored URL, so links can't be invented. Citation numbers that don't exist are dropped.

## Why RAG instead of uploading documents to a chatbot

- Answers are grounded in a fixed, inspectable set of official pages, and each one links back to its page.
- The bot can refuse when the documents don't cover a question, which a general chatbot rarely does.
- Updating knowledge means re-running `collect.py` and `ingest.py`, not retraining anything.
- It runs on free tools: a small local model for development and Gemini's free tier online.

## Data

43 official pages, each saved in English and Malay, so 86 documents (`data/sources.csv`, cleaned copies in `data/clean/`):

| Agency | Source | Documents (EN + MS) |
|---|---|---|
| JPN | jpn.gov.my FAQ pages (MyKad, birth, death, marriage, citizenship, adoption, complaints) | 14 |
| LHDN | hasil.gov.my individual tax pages and FAQ | 30 |
| JPJ | MyGOV portal (malaysia.gov.my) topic pages | 20 |
| KWSP | MyGOV portal (malaysia.gov.my) topic pages | 22 |

JPJ's own site didn't respond and KWSP's site blocks automated access with a bot check, so those two come from the official MyGOV portal, which publishes the same agency information. The portal draws its pages in the browser, so `collect.py` reads the same published text from the portal's content service and keeps the public page as the source link. Requests are spaced 2.5 seconds apart and each page is downloaded once.

## Results

Frozen test set: 40 questions written before any tuning (`eval/test_questions.csv`): 25 normal, 5 in Malay, 5 tricky (slang, abbreviations like "akaun 3", "PCB") and 5 out of scope. Local model: Qwen 2.5 3B (Q4) in Ollama.

| Version | Retrieval hit rate (top 5) | Top-1 hit rate | Answer correctness | Faithfulness | Correct refusals | Wrong refusals |
|---|---|---|---|---|---|---|
| **Baseline** (chunk 1500, top-5, vector search) | **100%** | **97%** | **89%** | **91%** | **100%** | **3%** |
| Chunk 800 (retrieval only) | 100% | 94% | not run | not run | 40%* | 0%* |
| + Hybrid search, BM25 + RRF (retrieval only) | 100% | 91% | not run | not run | 60%* | 0%* |
| Stricter prompt "v2" | 100% | 97% | 40% | 65% | 100% | 34% |
| **Final run**: baseline settings again, after code-review fixes | **100%** | **97%** | **86%** | **86%** | **80%** | **0%** |

\* Retrieval-only runs refuse on the similarity threshold alone, with no AI. The baseline scores 60% / 0% on that same measure; its 100% above includes the AI's own "I don't know" replies. Top-1 for the baseline comes from its retrieval-only run.

Answer correctness and faithfulness were **graded by hand**. The guide's AI-judge approach was tried first: with the same 3B model as judge, it agreed with hand grades on only 17 of 34 answered questions (50%) (it marked clearly correct answers such as "20 points" as wrong) and called every answer unfaithful. Grades are in the `correct_human` and `faithful_human` columns of `eval/results/*_graded.csv`. The first pass of grading was done by Claude (the AI assistant that helped build this) reading each answer against its reference; review and correct them yourself before quoting these numbers, then re-score with `python evaluate.py --summarize <file>`.

What the numbers say:

- **Retrieval is not the bottleneck.** The right page is in the top 5 for every in-scope question, so smaller chunks and hybrid search had nothing to fix. Both actually pushed the right chunk down from first place (top-1 97% → 94% and 91%), so the baseline settings stay.
- **The threshold alone can't separate in-scope from out-of-scope questions.** "How do I apply for a Malaysian passport?" scores 0.868, higher than the real question "lost ic second time what now" (0.807). The prompt's "I don't know" rule is what catches it, so both safeguards are needed.
- **A longer prompt hurt the small model badly.** Adding rules (copy numbers exactly, don't start with Yes or No) made Qwen 3B reply with fragments like "No" and wrongly refuse 34% of real questions (from 3%); correctness fell from 89% to 40%. The short prompt stays.
- **The same settings give different answers on a second run.** The final run used the baseline settings (the only code changes were the bilingual refusal message, citation parsing and removing "Read more" link lines from two pages). Qwen's answers still shifted: it now answered the Malay e-BE question it had refused, but it answered the passport question with made-up steps ("visit an NRD office") instead of refusing. Single runs of a small local model swing by a few points, so differences under about 5 points here aren't meaningful.
- **The remaining errors are the small model's.** It misread the income-tax rate table (said 14% instead of 6%), refused one Malay question whose answer was in the retrieved chunks, and didn't connect "Akaun 3" with the Flexible Account. A larger model (Gemini online) is the next thing to measure.

Re-run everything with `python evaluate.py --label "my change"`; retrieval-only comparisons take seconds with `--retrieval-only`.

## Tech stack

| Job | Tool | Why |
|---|---|---|
| Language | Python 3.11+ | Every AI library supports it first |
| Download and parse | requests, BeautifulSoup | Simple; FAQ accordions (`<details>`) map straight to Q/A pairs |
| Chunking | langchain-text-splitters | Splits on Q/A boundaries and sentences, not mid-word |
| Embeddings | `intfloat/multilingual-e5-small` | Free, runs on a laptop, handles English and Malay |
| Vector database | Chroma | Saved to a folder, no server; committed so the app needs no ingestion step |
| AI (local) | Ollama + `qwen2.5:3b` | Unlimited free tries while developing and evaluating |
| AI (online) | Gemini API free tier (`google-genai`) | Runs on Google's servers, so a free host can call it |
| App | Streamlit | Chat UI in under 100 lines |

## Run it locally (with Ollama)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
ollama pull qwen2.5:3b

streamlit run app.py          # uses the committed chroma_db/, nothing else needed
```

To rebuild the data from scratch:

```bash
python collect.py   # downloads into data/raw/ once, writes data/clean/
python ingest.py    # rebuilds chroma_db/
pytest              # tests for the cleaners, answer logic and scoring
python evaluate.py --label "baseline"
```

## Deploy online (with Gemini)

1. Create a free API key in Google AI Studio.
2. On [share.streamlit.io](https://share.streamlit.io), choose **Create app**, pick this repo and `app.py`.
3. In **Advanced settings → Secrets**, paste:
   ```toml
   GEMINI_API_KEY = "your-key"
   AI_PROVIDER = "gemini"
   ```
   Never commit the key; `.streamlit/secrets.toml` is git-ignored. If a key ever leaks, delete it in AI Studio and make a new one.
4. `GEMINI_MODEL` in `config.py` is `gemini-3.6-flash`, listed as the stable Flash model in Google's model docs in December 2026; check AI Studio in case it has changed. The Gemini path hasn't been run yet (it needs your key).

Free-tier data may be used by Google to improve its products. That's fine for public FAQ text, but don't send private data through it. The app limits each session to 20 questions to protect the free quota.

If the app runs out of memory on Streamlit Cloud, deploy the same repo to a free Hugging Face Space (Streamlit SDK) instead.

## Limitations and next steps

- Government rules change; answers are only as current as the last `collect.py` run (each page records its collection date, and MyGOV pages their last update). The app tells users to confirm on the agency's site.
- 43 pages cover common questions, not every service. Passports (Immigration) and many LHDN business topics aren't included.
- Measure answer quality with Gemini as the answer model, and use it as the AI judge to see whether a stronger judge agrees with the hand grades.
- Add a short glossary to the prompt for common slang ("akaun 3" = Flexible Account, "PCB" = MTD).
- Reranking with a multilingual cross-encoder (`BAAI/bge-reranker-v2-m3`) if top-1 retrieval drops as more pages are added.

## Project layout

```
config.py       all settings (model names, chunk size, top-k, threshold)
collect.py      Step 1: download and clean pages listed in data/sources.csv
ingest.py       Step 2: chunk, embed, store in chroma_db/
rag.py          Step 3: retrieve, refuse or answer, build citations
app.py          Step 4: Streamlit chat page
evaluate.py     Step 5: score the bot on eval/test_questions.csv
tests/          pytest tests at the three main seams
```
