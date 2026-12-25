"""Streamlit demo.   streamlit run src/app/streamlit_app.py"""
from __future__ import annotations

import streamlit as st

from src.agent.factory import load_agent

st.set_page_config(page_title="ScamTrace", page_icon="🔎")


@st.cache_resource(show_spinner="Loading models...")
def get_agent():
    return load_agent()


agent = get_agent()
st.title("ScamTrace")
st.caption("Paste a suspicious message. ScamTrace checks its wording, links it to known cases and cites official guidance.")
if agent.llm is not None and agent.config.use_llm:
    st.warning(f"Privacy: the message text is sent to the Claude API ({agent.llm.model}). Do not paste anything you do not want to share.")
else:
    st.info("No LLM is configured: everything runs on this machine.")

message = st.text_area("Message", height=160, max_chars=2000, placeholder="Dear customer, your KYC expires today...")
if st.button("Investigate", type="primary", disabled=not message.strip()):
    r = agent.investigate(message)
    if r["needs_human_review"]:
        st.warning(f"Needs human review: {r['review_reason']}")
        st.write(f"Tentative verdict (not final): **{r['tentative_verdict']}**")
    elif r["verdict"] == "scam":
        st.error(f"Likely scam: {r['scam_type']}")
    else:
        st.success("No sign of a scam found (not a guarantee)")
    st.metric("Confidence", f"{r['confidence']:.0%}")
    st.subheader("Next steps")
    for step in r["next_steps"]:
        st.markdown(f"- {step['text']}" + (f" *[{', '.join(step['sources'])}]*" if step["sources"] else ""))
    st.subheader("Evidence")
    for e in r["evidence"]:
        label = e["source"] + (f" [{e['id']}]" if "id" in e else "")
        st.markdown(f"**{label}**: {e['detail']}" + (f"  \n*{e['citation']}*" if "citation" in e else ""))
    if r["linked_cases"]:
        st.write("Linked cases:", ", ".join(r["linked_cases"]))
    with st.expander("Details"):
        st.json({k: r[k] for k in ("entities", "flags", "retries", "tool_calls", "latency_ms", "usage")})
