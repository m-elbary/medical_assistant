# Intelligent Medical Assistant (educational prototype)

## Run
1. `pip install -r requirements.txt`
2. Put your keys in `.env` (console.groq.com/keys, aistudio.google.com/apikey)
3. `streamlit run app.py`
4. `python evaluate.py cases` and `python evaluate.py image`

## Flow
orchestrator > image / clinical / labs (only for supplied inputs) > research > verify > report.
On a conflict, verify sends the image back once, searches again, then abstains if still unresolved.

## Still to do
- Add more test cases, including image and symptom conflicts.
- Check by hand that each cited abstract supports its claim (citation correctness).
  The code only checks that the PMID was retrieved.
- Optional: local CNN with Grad-CAM heatmaps; local Ollama fallback (now a failed model leads to abstaining).
- Report your own results and limitations. Image and symptom data are not from the same patients.
