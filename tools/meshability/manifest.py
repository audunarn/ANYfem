"""Versioned case manifest for the meshability matrix (plan 2.3).

``cases(profile)`` returns the ordered case specs. Profiles:
- ``full``: the product matrix (14 details x 4 levels x 4 local settings x 3 methods, plus the
  non-commensurate set at L1) and the diagnostic sub-matrix (quad_first with T3 set to warning).
- ``smoke``: a fixed subset of the full matrix (same ids, same specs).
- ``confirm``: the cut confirmation models C1/C2 (run separately; 600 s timeout).

Success rates use a fixed denominator: product cases minus manifest-listed reserved refusals.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MANIFEST_VERSION = "meshability-manifest-v1"
LEVELS = ("L0", "L1", "L2", "L3")
LOCAL = ("none", "t1", "t2", "t4")
NONCOMMENSURATE = ("nc7071", "nc5")
METHODS = ("auto", "quad_first", "native")
DIAGNOSTIC_METHOD = "qf_t3warn"
DETAIL_TIMEOUT_S = 120
CUT_TIMEOUT_S = 600


def _detail_tables():
    import builders
    h0, expected = {"D01": 0.040}, {"D01": "success"}
    for name in ("builders_a", "builders_b"):
        try:
            module = __import__(name)
        except ImportError:
            continue
        h0.update(module.H0)
        expected.update(module.EXPECTED)
    return dict(sorted(h0.items())), expected


def level_size(h0, level):
    k = LEVELS.index(level)
    return h0 / math.sqrt(2.0) ** k


def _spec(detail, h0, level, local, method, expected):
    return {"id": f"{detail}-{level}-{local}-{method}", "detail": detail, "level": level, "h0": h0,
            "size": level_size(h0, level), "local": local, "method": method,
            "expected": expected, "product": method in METHODS, "timeout_s": DETAIL_TIMEOUT_S,
            "manifest": MANIFEST_VERSION}


def full():
    h0s, expected = _detail_tables()
    out = []
    for d, h0 in h0s.items():
        exp = expected.get(d, "success")
        for level in LEVELS:
            for local in LOCAL:
                for method in METHODS:
                    out.append(_spec(d, h0, level, local, method, exp))
        for local in NONCOMMENSURATE:
            for method in METHODS:
                out.append(_spec(d, h0, "L1", local, method, exp))
        # Diagnostic census sub-matrix: excluded from success rates.
        for local in ("t2", "t4", *NONCOMMENSURATE):
            out.append(_spec(d, h0, "L1", local, DIAGNOSTIC_METHOD, exp))
    return out


SMOKE_KEYS = (("L0", "none", "auto"), ("L2", "t4", "auto"), ("L1", "nc7071", "auto"), ("L1", "t2", "native"),
              ("L1", "t2", "quad_first"))


def smoke():
    return [c for c in full() if (c["level"], c["local"], c["method"]) in SMOKE_KEYS]


def confirm():
    import cut_builders
    out = []
    for name, variants in cut_builders.CONFIRM_CASES.items():
        for tag, args in variants.items():
            out.append({"id": f"{name}-{tag}", "detail": name, "builder_args": args, "size": args.get("size"),
                        "local": "none", "method": args.get("method", "auto"), "expected": "success",
                        "product": False, "timeout_s": CUT_TIMEOUT_S, "manifest": MANIFEST_VERSION,
                        "level": tag, "h0": None})
    return out


def cases(profile):
    return {"full": full, "smoke": smoke, "confirm": confirm}[profile]()


def denominator(case_list, reserved_ids=()):
    product = [c for c in case_list if c["product"]]
    return [c for c in product if c["expected"] != "reserved" and c["id"] not in set(reserved_ids)]


if __name__ == "__main__":
    for p in ("full", "smoke"):
        cs = cases(p)
        print(p, len(cs), "product", sum(c["product"] for c in cs))
