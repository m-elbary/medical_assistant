"""Callable tools: LLM calls, lab flags, PDF text, PubMed, citation check."""
import io, json, os, time
import pandas as pd, pdfplumber, requests
from dotenv import load_dotenv
from groq import Groq
from google import genai
from google.genai import types

load_dotenv()
TEXT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
VISION_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
LOG = []  # one entry per tool call: name, ok, seconds, tokens

def call(name, fn, fallback, retries=3):
    """Run a tool with retry, fallback and logging. fn returns (result, tokens)."""
    for i in range(retries):
        start = time.time()
        try:
            result, tokens = fn()
            LOG.append(dict(tool=name, ok=True, seconds=time.time() - start, tokens=tokens))
            return result
        except Exception as e:
            LOG.append(dict(tool=name, ok=False, seconds=time.time() - start, tokens=0, error=str(e)[:200]))
            if i < retries - 1:
                time.sleep(5 * (i + 1))
    return fallback

def llm(prompt):
    def run():
        r = Groq().chat.completions.create(
            model=TEXT_MODEL, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt + "\nReply with a JSON object only."}])
        return json.loads(r.choices[0].message.content), r.usage.total_tokens
    return call("groq_llm", run, {"error": "text model unavailable"})

def vision(image_bytes, mime, prompt):
    def run():
        r = genai.Client().models.generate_content(
            model=VISION_MODEL,
            contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime), prompt],
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0))
        return json.loads(r.text), r.usage_metadata.total_token_count
    return call("gemini_vision", run, {"error": "image model unavailable"})

def lab_flags(csv_text):
    """CSV columns: test,value,unit,low,high. Uses only the supplied ranges."""
    def run():
        df = pd.read_csv(io.StringIO(csv_text))
        for c in ("value", "low", "high"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        def flag(r):
            if pd.isna(r[["value", "low", "high"]]).any(): return "unknown"
            return "low" if r.value < r.low else "high" if r.value > r.high else "normal"
        df["flag"] = df.apply(flag, axis=1)
        return df.to_dict("records"), 0
    return call("lab_flags", run, [], retries=1)

def pdf_text(data):
    def run():
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)[:6000], 0
    return call("pdf_text", run, "", retries=1)

def pubmed(query, n=4):
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    def run():
        ids = requests.get(base + "esearch.fcgi", timeout=20, params=dict(
            db="pubmed", term=query, retmax=n, sort="relevance", retmode="json")).json()["esearchresult"]["idlist"]
        if not ids: return [], 0
        time.sleep(0.4)  # respect NCBI rate limit
        xml = requests.get(base + "efetch.fcgi", timeout=20, params=dict(
            db="pubmed", id=",".join(ids), retmode="xml")).text
        import xml.etree.ElementTree as ET
        out = []
        for a in ET.fromstring(xml).findall("PubmedArticle"):
            text = lambda p: " ".join("".join(e.itertext()) for e in a.findall(p))
            pmid = a.findtext(".//PMID")
            out.append(dict(pmid=pmid, title=text(".//ArticleTitle"), abstract=text(".//AbstractText")[:900],
                            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"))
        return out, 0
    return call("pubmed", run, [])

def check_citations(claims, evidence):
    """Drop PMIDs that were never retrieved, and claims left without a source."""
    known = {e["pmid"] for e in evidence}
    for c in claims:
        c["pmids"] = [str(p) for p in c.get("pmids", []) if str(p) in known]
    return [c for c in claims if c["pmids"]]
