"""Prints the nodes that actually run for an API graph: from the output node back, following only the chosen side of every switch."""
import json, sys
g = json.load(open(sys.argv[1]))
out = sys.argv[2] if len(sys.argv) > 2 else "32"

def val(x):
    while isinstance(x, list):
        n = g[x[0]]
        x = n["inputs"].get("value", n["inputs"])
    return x

seen, order = set(), []
def visit(nid):
    if nid in seen:
        return
    seen.add(nid)
    n = g[nid]
    ins = n["inputs"]
    if n["class_type"] == "ComfySwitchNode":
        pick = "on_true" if val(ins["switch"]) else "on_false"
        keys = [pick]
    else:
        keys = [k for k, v in ins.items() if isinstance(v, list)]
    for k in keys:
        if isinstance(ins.get(k), list):
            visit(ins[k][0])
    order.append(nid)
visit(out)
for nid in order:
    n = g[nid]
    ins = n["inputs"]
    sc = {k: (v if not isinstance(v, str) or len(v) < 60 else v[:60] + "...") for k, v in ins.items() if not isinstance(v, list)}
    ln = {k: v[0] for k, v in ins.items() if isinstance(v, list)}
    print(nid, n["class_type"], "|", n["_meta"]["title"], "|", json.dumps(sc, ensure_ascii=False)[:200], "| from", ln)
