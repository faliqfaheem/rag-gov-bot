"""Step 4: Streamlit chat page. A thin layer over rag.answer()."""
import csv
import datetime
import traceback

import streamlit as st

import config
import rag

st.set_page_config(page_title="Malaysian gov services help bot", page_icon="🇲🇾")
st.title("Malaysian gov services help bot")
st.caption("Ask about JPJ, LHDN, KWSP or JPN in English or Bahasa Melayu.")

with st.sidebar:
    st.markdown("Answers come only from official pages of **JPJ, LHDN, KWSP and JPN** "
                "(agency websites and the MyGOV portal), with a source link for every answer.")
    st.warning("Answers may be out of date. Always confirm important details on the agency's own website.")
    debug = st.toggle("Show retrieved chunks (debug)")


@st.cache_resource(show_spinner="Loading the search index…")
def warm_up():
    rag.retrieve("warm up")  # loads the embedding model and Chroma once per server


warm_up()

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.asked = 0

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if debug and m.get("hits"):
            with st.expander("Retrieved chunks"):
                for h in m["hits"]:
                    sim = h.get("similarity")
                    label = f"**{h['meta'].get('title')}** ({h['meta']['file']}"
                    label += f", similarity {sim:.3f})" if sim is not None else ")"
                    st.markdown(label)
                    st.text(h["text"][:600])

if question := st.chat_input("e.g. How do I renew my driving licence?"):
    if st.session_state.asked >= config.MAX_QUESTIONS_PER_SESSION:
        st.info(f"You've reached the limit of {config.MAX_QUESTIONS_PER_SESSION} questions for this session. "
                "Please come back later.")
        st.stop()
    st.session_state.asked += 1
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Searching official documents…"):
        try:
            result = rag.answer(question)
        except Exception:  # e.g. the AI service is down or the free quota ran out
            traceback.print_exc()  # shows the real cause in the Streamlit Cloud logs
            st.session_state.messages.pop()
            st.error("Sorry, the answer service isn't available right now. Please try again later.")
            st.stop()
    text = result["answer"]
    if result["sources"]:
        text += "\n\n**Sources**\n" + "\n".join(
            f"[{s['n']}] [{s['title']}]({s['url']})" for s in result["sources"])
    st.session_state.messages.append({"role": "assistant", "content": text, "hits": result["hits"]})
    st.session_state.last = (question, result["answer"])
    st.rerun()  # redraw so the new messages show in the loop above

# Outside the input block so it still works after a rerun.
if st.session_state.get("last") and st.button("Report wrong answer"):
    with open("feedback.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.datetime.now().isoformat(), *st.session_state.last])
    st.toast("Thanks, logged for review.")
