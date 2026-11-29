#!/usr/bin/env python3
"""Audit CUDA kernel SASS instruction mix, register usage, and spills from .o/.cubin files."""
import json, os, re, subprocess, sys
from collections import Counter

CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump"

CATS = [
    ("IMMA", re.compile(r"^(?:@\S+\s+)?IMMA\b")),
    ("HMMA", re.compile(r"^(?:@\S+\s+)?HMMA\b")),
    ("QMMA", re.compile(r"^(?:@\S+\s+)?(?:QMMA|DMMA|BMMA)\b")),
    ("FFMA_FADD_FMUL", re.compile(r"^(?:@\S+\s+)?(?:FFMA|FADD|FMUL|FMNMX|FSETP|FSEL|MUFU|HFMA2|HADD2|HMUL2|F2F|F2I|I2F|I2FP|F2FP)\b")),
    ("IADD3_IMAD_INT", re.compile(r"^(?:@\S+\s+)?(?:IADD3|IMAD|IABS|IMNMX|ISCADD|LEA|LOP3|SHF|BFE|BFI|PRMT|POPC|FLO|VIADD|VABSDIFF)\b")),
    ("ISETP_SEL", re.compile(r"^(?:@\S+\s+)?(?:ISETP|PLOP3|PSETP|P2R|R2P|SEL|CS2R|S2R)\b")),
    ("SHFL", re.compile(r"^(?:@\S+\s+)?SHFL\b")),
    ("LDS", re.compile(r"^(?:@\S+\s+)?(?:LDS|LDSM)\b")),
    ("STS", re.compile(r"^(?:@\S+\s+)?STS\b")),
    ("LDG_CPASYNC", re.compile(r"^(?:@\S+\s+)?(?:LDG|LDGSTS|LD\.E)\b")),
    ("STG", re.compile(r"^(?:@\S+\s+)?(?:STG|ST\.E)\b")),
    ("LDL_STL_SPILL", re.compile(r"^(?:@\S+\s+)?(?:LDL|STL)\b")),
    ("MOV_UPR", re.compile(r"^(?:@\S+\s+)?(?:MOV|UMOV|ULDC|LDC|UIADD3|UIMAD|ULOP3|USHF|UISETP|ULEA|UPRMT|R2UR|UR2R|S2UR|VOTE|BAR|MEMBAR|DEPBAR|ERRBAR|NOP|BRA|EXIT|RET|CALL|WARPSYNC|NANOSLEEP|FENCE)\b")),
]

def parse_sass(sass_text):
    kernels = {}
    cur = None
    for line in sass_text.splitlines():
        m = re.match(r"^\s*Function\s*:\s*(\S+)", line)
        if m:
            cur = m.group(1)
            kernels[cur] = {"total": 0, "cats": Counter(), "opcodes": Counter()}
            continue
        if cur is None:
            continue
        im = re.match(r"^\s*/\*[0-9a-fA-F]+\*/\s+(.*?)\s*;", line)
        if not im:
            continue
        inst = im.group(1).strip()
        if not inst or inst.startswith("."):
            continue
        kernels[cur]["total"] += 1
        toks = inst.split()
        op = toks[1] if toks[0].startswith("@") and len(toks) > 1 else toks[0]
        base_op = op.split(".")[0]
        kernels[cur]["opcodes"][base_op] += 1
        matched = False
        for cname, creg in CATS:
            if creg.match(inst):
                kernels[cur]["cats"][cname] += 1
                matched = True
                break
        if not matched:
            kernels[cur]["cats"]["OTHER"] += 1
    return kernels

def main():
    objs = sys.argv[1:]
    out = {}
    for obj in objs:
        res = subprocess.run([CUOBJDUMP, "--dump-sass", obj], capture_output=True, text=True, check=True)
        res_u = subprocess.run([CUOBJDUMP, "--dump-resource-usage", obj], capture_output=True, text=True, check=True)
        parsed = parse_sass(res.stdout)
        res_info = {}
        cur_f = None
        for line in res_u.stdout.splitlines():
            fm = re.match(r"^\s*Function\s+(\S+):", line)
            if fm:
                cur_f = fm.group(1)
                res_info[cur_f] = line.strip()
            elif cur_f and ("REG:" in line or "SMEM:" in line or "STACK:" in line or "SHARED:" in line):
                res_info[cur_f] += " " + line.strip()
        out[os.path.basename(obj)] = {"kernels": {}, "resource_raw": res_info}
        for k, v in parsed.items():
            total = v["total"]
            out[os.path.basename(obj)]["kernels"][k] = {
                "total": total,
                "cats": dict(v["cats"]),
                "top_opcodes": v["opcodes"].most_common(18),
            }
            print("=== %s :: %s (total=%d) ===" % (os.path.basename(obj), k, total))
            if k in res_info:
                print("  RES:", res_info[k])
            for c, _ in CATS + [("OTHER", None)]:
                cnt = v["cats"].get(c, 0)
                if cnt:
                    print("  %-16s: %5d (%5.1f%%)" % (c, cnt, 100.0 * cnt / max(1, total)))
            print("  TOP:", ", ".join("%s:%d" % (op, n) for op, n in v["opcodes"].most_common(12)))
    if os.environ.get("SASS_JSON"):
        with open(os.environ["SASS_JSON"], "w") as f:
            json.dump(out, f, indent=2)

if __name__ == "__main__":
    main()
