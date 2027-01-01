"""Persistent Irodori acting-tag worker.

Protocol: one JSON object per line on stdin/stdout.
  stdin : {"id": "<str>", "text": "<str>", "context": "<str|null>"}
  stdout: {"id": "<str>", "tagged": "<str>"}
          or {"id": "<str>", "error": "<str>"}
First stdout line after model load: {"ready": true}
All logs go to stderr; stdout is reserved for protocol JSON.
"""
from __future__ import annotations

import json
import os
import sys
import traceback

# Reserve real stdout (fd 1) for JSON protocol at the fd level; anything the
# libraries print to fd 1 goes to stderr instead.
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
_PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1, newline="\n")
sys.stdout = sys.stderr
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")


def _emit(obj: dict) -> None:
    _PROTO_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def main() -> int:
    _log("[acting_worker] loading model")
    from irodori_acting import ActingTagger

    tagger = ActingTagger()
    _log("[acting_worker] model ready")
    _emit({"ready": True})
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req_id = None
        try:
            req = json.loads(raw)
            req_id = str(req.get("id") or "")
            text = str(req.get("text") or "").strip()
            if not req_id or not text:
                raise ValueError("id and text are required")
            context = req.get("context")
            context = str(context).strip() if context else ""
            if context:
                tagged = tagger.predict(text, context=context)
            else:
                tagged = tagger.predict(text)
            _emit({"id": req_id, "tagged": str(tagged)})
        except Exception as exc:
            _log(f"[acting_worker] error id={req_id}: {exc}\n{traceback.format_exc()}")
            if req_id is not None:
                _emit({"id": req_id, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
