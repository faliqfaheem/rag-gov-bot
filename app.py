"""Step 4: Streamlit chat page. A thin layer over rag.answer()."""
import csv
import datetime
import html
import pathlib
import traceback

import streamlit as st

import config
import rag

st.set_page_config(page_title="Malaysian gov services help bot", page_icon="🇲🇾", layout="centered")
st.markdown(f"<style>{pathlib.Path(__file__).with_name('style.css').read_text()}</style>",
            unsafe_allow_html=True)

AGENCIES = [
    ("JPJ", "Road Transport Department", "Driving licences, road tax, KEJARA points"),
    ("LHDN", "Inland Revenue Board", "Income tax, e-Filing, refunds, reliefs"),
    ("KWSP", "Employees Provident Fund", "EPF accounts, contributions, withdrawals"),
    ("JPN", "National Registration Department", "MyKad, birth, marriage, citizenship"),
]
STARTERS = [
    "How do I renew my driving licence?",
    "When is the e-Filing deadline for employment income?",
    "Boleh saya keluarkan KWSP pada umur 50?",
    "Will my MyKad number change with the new MyKad?",
]


def agency_list():
    rows = "".join(
        f"<li><b>{a}</b><span>{name}</span><small>{topics}</small></li>" for a, name, topics in AGENCIES)
    return f'<ul class="agencies">{rows}</ul>'


def sources_html(sources):
    items = "".join(
        f'<li><span class="n">{s["n"]}</span><a href="{html.escape(s["url"])}" target="_blank">'
        f'{html.escape(s["title"] or s["url"])}</a></li>' for s in sources)
    return f'<div class="sources"><p>Sources</p><ol>{items}</ol></div>'


st.markdown(
    '<header class="masthead"><h1>Malaysian gov services help bot</h1>'
    "<p>Answers about JPJ, LHDN, KWSP and JPN services, taken only from official pages, "
    "with the source for every answer. Ask in English or Bahasa Melayu.</p></header>",
    unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### About these answers")
    st.markdown("The bot reads 43 official pages from the agencies' websites and the MyGOV portal. "
                "If those pages don't cover your question, it says so instead of guessing.")
    st.markdown("Rules change. Confirm anything important on the agency's own website before you act on it.")
    debug = st.toggle("Show the passages each answer used")
    if st.button("New chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pop("last", None)
        st.rerun()


@st.cache_resource(show_spinner="Loading the search index…")
def warm_up():
    rag.retrieve("warm up")  # loads the embedding model and Chroma once per server


warm_up()

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.asked = 0


AVATARS = {"user": "🙂", "assistant": "🏛️"}


def show(m):
    with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
        if m.get("error"):
            st.error(m["content"])
            return
        st.markdown(m["content"])
        if m.get("sources"):
            st.markdown(sources_html(m["sources"]), unsafe_allow_html=True)
        if debug and m.get("hits"):
            with st.expander("Passages used"):
                for h in m["hits"]:
                    sim = h.get("similarity")
                    label = f"**{h['meta'].get('title')}** ({h['meta']['file']}"
                    label += f", similarity {sim:.3f})" if sim is not None else ")"
                    st.markdown(label)
                    st.text(h["text"][:600])


def ask(question):
    """Add the question to the history; the loop below answers it."""
    if st.session_state.asked >= config.MAX_QUESTIONS_PER_SESSION:
        st.info(f"This session has reached its limit of {config.MAX_QUESTIONS_PER_SESSION} questions. "
                "Come back later to ask more.")
        return
    st.session_state.asked += 1
    st.session_state.messages.append({"role": "user", "content": question})


def first_unanswered():
    """Index of the first question with no answer after it. A question can be left
    unanswered if a new one was sent while it was still being answered."""
    msgs = st.session_state.messages
    for i, m in enumerate(msgs):
        if m["role"] == "user" and (i + 1 == len(msgs) or msgs[i + 1]["role"] == "user"):
            return i
    return None


def answer_into_history(i):
    question = st.session_state.messages[i]["content"]
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Searching official pages…"):
            try:
                result = rag.answer(question)
                reply = {"role": "assistant", "content": result["answer"],
                         "sources": result["sources"], "hits": result["hits"]}
                st.session_state.last = (question, result["answer"])
            except Exception:  # e.g. the AI service is down or the free quota ran out
                traceback.print_exc()  # shows the real cause in the Streamlit Cloud logs
                reply = {"role": "assistant", "error": True,
                         "content": "The answer service didn't respond. Wait a minute, then ask again."}
    st.session_state.messages.insert(i + 1, reply)
    st.rerun()  # redraw the whole history with the answer in place


# Read the input before answering anything: a question sent while another is still
# being answered would otherwise be lost, because answering stops the run early.
if question := st.chat_input("Ask about licences, tax, EPF or MyKad…"):
    ask(question)

if not st.session_state.messages:
    st.markdown(agency_list(), unsafe_allow_html=True)
    st.markdown('<p class="try">Try one of these, or type your own question below.</p>',
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(STARTERS):
        if cols[i % 2].button(q, key=f"starter{i}", use_container_width=True):
            ask(q)
            st.rerun()  # hide the starters before answering

pending = first_unanswered()
for i, m in enumerate(st.session_state.messages):
    show(m)
    if i == pending:
        answer_into_history(i)  # shows a "Searching…" bubble right under the question

# Outside the input block so it still works after a rerun.
if st.session_state.get("last") and st.button("Report a wrong answer", type="tertiary"):
    with open("feedback.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.datetime.now().isoformat(), *st.session_state.last])
    st.toast("Reported. Thanks, it will be reviewed.")
