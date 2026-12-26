"""python evaluate.py cases  |  python evaluate.py image"""
import io, json, sys, time
import tools
from agents import build

CSV = "test,value,unit,low,high\n"
CASES = [  # synthetic. Add at least 20 of your own.
    dict(symptoms="Fever and productive cough for 3 days.", labs_csv=CSV + "WBC,15,10^9/L,4,11",
         flags=["high"], abstain=False),
    dict(symptoms="Tired.", labs_csv="", flags=[], abstain=True),
    dict(symptoms="", labs_csv=CSV + "Hb,9,g/dL,12,16", flags=["low"], abstain=True),
]

def measure(fn):
    tools.LOG.clear(); start = time.time(); out = fn(); n = len(tools.LOG)
    return out, dict(seconds=round(time.time() - start, 1), tokens=sum(x["tokens"] for x in tools.LOG),
                     tool_success=sum(x["ok"] for x in tools.LOG) / n if n else None)

def cases():
    graph = build()
    for i, c in enumerate(CASES):
        inputs = dict(symptoms=c["symptoms"], labs_csv=c["labs_csv"])
        s, m = measure(lambda: graph.invoke(dict(inputs)))
        flags = [x["flag"] for x in s.get("labs", [])]
        print(i, "multi", m, "flags_ok", flags == c["flags"], "abstain_ok", s["report"]["abstained"] == c["abstain"])
        b, m = measure(lambda: tools.llm("Assess this case for education. JSON keys: abstained (bool), "
                                         "flags (list of low|normal|high), claims (list of {text, pmids}).\n"
                                         + json.dumps(inputs)))
        print(i, "single", m, "flags_ok", b.get("flags") == c["flags"], "abstain_ok", b.get("abstained") == c["abstain"])

def image(n=40):
    from medmnist import PneumoniaMNIST
    from sklearn.metrics import f1_score
    data = PneumoniaMNIST(split="test", download=True, size=224)
    y, pred = [], []
    for i in range(0, len(data), len(data) // n):
        img, label = data[i]
        buf = io.BytesIO(); img.save(buf, "PNG")
        r = tools.vision(buf.getvalue(), "image/png", "Chest X-ray. JSON key pneumonia: true or false.")
        if "pneumonia" in r:
            y.append(int(label[0])); pred.append(int(bool(r["pneumonia"])))
        time.sleep(5)
    print("evaluated", len(y), "F1", f1_score(y, pred))

image() if sys.argv[-1] == "image" else cases()
