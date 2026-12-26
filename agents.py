"""Orchestrator plus image, clinical, lab, research, verification and report agents."""
import json
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
import tools

class State(TypedDict, total=False):
    image: bytes
    mime: str
    symptoms: str
    labs_csv: str
    queue: list
    image_findings: dict
    clinical: dict
    labs: list
    evidence: list
    verdict: dict
    rounds: int
    report: dict
    trace: list

def step(s, name, **update):
    return dict(update, queue=s["queue"][1:], trace=s.get("trace", []) + [name])

def orchestrator(s):
    plan = [n for n, key in (("image", "image"), ("clinical", "symptoms"), ("labs", "labs_csv")) if s.get(key)]
    return dict(queue=plan + ["research", "verify"], rounds=0, trace=["plan: " + ", ".join(plan)])

def image_agent(s):
    prompt = ("Educational exercise, not diagnosis. Describe this medical image. JSON keys: modality, "
              "findings (list), impression, confidence (0-1), quality_problems (list). Do not guess.")
    if s.get("rounds"):
        prompt += " Second look. Check specifically: " + s["verdict"].get("recheck", "")
    return step(s, "image", image_findings=tools.vision(s["image"], s["mime"], prompt))

def clinical_agent(s):
    out = tools.llm("Extract only what is stated. JSON keys: symptoms (list), history (list), "
                    "duration, red_flags (list).\nText: " + s["symptoms"])
    return step(s, "clinical", clinical=out)

def lab_agent(s):
    return step(s, "labs", labs=tools.lab_flags(s["labs_csv"]))

def facts(s):
    return json.dumps({k: s.get(k) for k in ("image_findings", "clinical", "labs")}, default=str)

def research_agent(s):
    hint = s.get("verdict", {}).get("recheck", "")
    q = tools.llm("Write one short PubMed query (3-6 keywords) for these findings. JSON key: query.\n"
                  + facts(s) + "\nFocus: " + hint).get("query", "")
    found = tools.pubmed(q) if q else []
    merged = {e["pmid"]: e for e in s.get("evidence", []) + found}
    return step(s, "research: " + q, evidence=list(merged.values()))

def verify_agent(s):
    v = tools.llm(
        "You verify a multi-agent medical exercise. JSON keys: conflict (bool: image findings disagree "
        "with symptoms or labs), sufficient (bool), recheck (what to look at again), reasons (list), "
        "uncertainty (low|medium|high).\nData: " + facts(s) + "\nEvidence: " + json.dumps(s["evidence"]))
    rounds = s.get("rounds", 0)
    out = step(s, "verify", verdict=v)
    if v.get("conflict") and s.get("image") and rounds < 1:  # one feedback loop only
        out.update(queue=["image", "research", "verify"], rounds=rounds + 1)
    else:
        out["queue"] = ["report"]
    return out

def report_agent(s):
    v = s["verdict"]
    reasons = list(v.get("reasons", []))
    if sum(bool(s.get(k)) for k in ("image", "symptoms", "labs_csv")) < 2: reasons.append("Fewer than two input types.")
    if not s.get("evidence"): reasons.append("No published evidence retrieved.")
    if s.get("image") and "error" in s.get("image_findings", {}): reasons.append("Image analysis failed.")
    abstain = (not v.get("sufficient") or bool(v.get("conflict")) or len(reasons) > len(v.get("reasons", [])))
    claims = []
    if not abstain:
        r = tools.llm("Write a cautious educational assessment. JSON key: claims = list of "
                      "{text, pmids}. Cite only PMIDs whose abstract supports the text.\nData: "
                      + facts(s) + "\nEvidence: " + json.dumps(s["evidence"]))
        claims = tools.check_citations(r.get("claims", []), s["evidence"])
        if not claims:
            abstain, reasons = True, reasons + ["No claim had a valid citation."]
    report = dict(abstained=abstain, claims=claims, reasons=reasons,
                  uncertainty="high" if abstain else v.get("uncertainty", "high"))
    return step(dict(s, queue=["report"]), "report", report=report)

def build():
    g = StateGraph(State)
    nodes = dict(image=image_agent, clinical=clinical_agent, labs=lab_agent,
                 research=research_agent, verify=verify_agent, report=report_agent)
    g.add_node("orchestrator", orchestrator)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, "orchestrator")
    route = lambda s: s["queue"][0] if s["queue"] else END
    for name in ["orchestrator", *nodes]:
        g.add_conditional_edges(name, route, [*nodes, END])
    return g.compile()
