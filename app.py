import json, pandas as pd, streamlit as st
import tools
from agents import build

st.set_page_config(page_title="Medical Assistant (educational)", layout="wide")
st.title("Intelligent medical assistant")
st.warning("Educational prototype, not a diagnosis. Use only public or synthetic data.")

img = st.file_uploader("Medical image", type=["png", "jpg", "jpeg"])
text = st.text_area("Symptoms and history")
pdf = st.file_uploader("PDF report (optional)", type="pdf")
labs = st.text_area("Lab results (CSV)", "test,value,unit,low,high\nWBC,15.2,10^9/L,4,11")

if st.button("Run assessment"):
    tools.LOG.clear()
    symptoms = text + ("\n" + tools.pdf_text(pdf.getvalue()) if pdf else "")
    state = dict(symptoms=symptoms.strip(), labs_csv=labs.strip())
    if img:
        state.update(image=img.getvalue(), mime=img.type)
    with st.spinner("Agents working..."):
        s = build().invoke(state)
    r = s["report"]
    st.subheader("Assessment")
    if r["abstained"]:
        st.error("Not enough consistent evidence to give an assessment.")
    for c in r["claims"]:
        st.markdown(c["text"] + " " + " ".join(
            f"[PMID {p}](https://pubmed.ncbi.nlm.nih.gov/{p}/)" for p in c["pmids"]))
    st.write("Uncertainty:", r["uncertainty"])
    for reason in r["reasons"]:
        st.write("- " + str(reason))
    if s.get("image_findings"):
        st.subheader("Image findings"); st.json(s["image_findings"])
    if s.get("labs"):
        st.subheader("Lab flags"); st.dataframe(pd.DataFrame(s["labs"]))
    with st.expander("Agent trace and tool log"):
        st.write(s["trace"]); st.dataframe(pd.DataFrame(tools.LOG))
    st.download_button("Download report", json.dumps(r, indent=2), "report.json")
