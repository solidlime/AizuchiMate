from __future__ import annotations

import os
import queue
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


class BcGate:
    """Server-side backchannel gate: listening + user speaking + cooldown."""

    def __init__(self, cooldown_sec: float = 1.2, speech_window_sec: float = 0.3):
        self.cooldown_sec = float(cooldown_sec)
        self.speech_window_sec = float(speech_window_sec)

    def should_emit(
        self,
        *,
        state: str,
        now: float,
        last_bc_time: float | None,
        last_voice_time: float | None,
        should_backchannel: bool,
    ) -> bool:
        if not should_backchannel or state != "listening":
            return False
        if last_voice_time is None or (now - last_voice_time) > self.speech_window_sec:
            return False
        if last_bc_time is not None and (now - last_bc_time) + 1e-9 < self.cooldown_sec:
            return False
        return True


def interpret_to_bc(info: dict[str, Any]) -> dict[str, Any]:
    """Normalize maai interpret_bc_type output (v3 and legacy shapes) into a bc event."""
    should = bool(info.get("should_backchannel", False))
    code = info.get("predicted_code") or info.get("code")
    name = info.get("short_name_ja") or info.get("label_ja") or info.get("name")
    role = info.get("pragmatic_role_ja") or info.get("role") or ""
    p_bc = info.get("p_bc")
    candidates = info.get("candidates") or info.get("top_k") or []
    if isinstance(candidates, dict):
        candidates = [candidates]
    top = candidates[0] if candidates else {}
    if info.get("predicted_id_1based") is not None:
        code = f"C{int(info['predicted_id_1based'])}"
    elif not code and top.get("id_1based") is not None:
        code = f"C{int(top['id_1based'])}"
    if not code:
        code = top.get("code") or top.get("bc_type")
    if not name:
        name = top.get("name") or top.get("short_name_ja") or top.get("label_ja") or code or ""
    if not role:
        role = top.get("role") or top.get("pragmatic_role_ja") or ""
    if isinstance(code, int) or (isinstance(code, str) and code.isdigit()):
        code = f"C{int(code)}"
    if not code:
        code = "C1"
    if p_bc is None:
        p_bc = top.get("p_bc", top.get("joint_probability", top.get("probability", 0.0)))
    return {
        "should_backchannel": should,
        "code": str(code),
        "name": str(name or ""),
        "role": str(role or ""),
        "p_bc": round(float(p_bc or 0.0), 3),
    }


class MaaiBcEngine:
    """Thin wrapper around maai.Maai(mode='bc_type', ver3): ch1=user, ch2=system(silent)."""

    def __init__(
        self,
        size: str | None = None,
        device: str | None = None,
        lang: str = "jp",
        model_type: str = "ver3",
        timing_threshold: float = 0.5,
        top_k: int = 2,
    ):
        import maai
        from maai import MaaiInput

        self._top_k = int(top_k)
        self._timing_threshold = float(timing_threshold)
        # Local copy of the Nemotron ONNX folder avoids ONNX Runtime's external-data
        # validation failure on Hugging Face cache symlinks on Windows.
        nemotron_dir = Path(
            os.environ.get("MAAI_NEMOTRON_DIR") or (ROOT / "vendor" / "maai_nemotron")
        )
        extra: dict[str, Any] = {}
        if (nemotron_dir / "ring_state.pt").is_file():
            extra["nemotron_onnx_dir"] = str(nemotron_dir)
        # Optional CPU runtime tuning (env-driven; unset keeps maai defaults).
        for env_key, arg_key in (
            ("MAAI_MIMI_THREADS", "mimi_onnx_cpu_intra_threads"),
            ("MAAI_NEMOTRON_THREADS", "nemotron_onnx_cpu_intra_threads"),
        ):
            if os.environ.get(env_key):
                extra[arg_key] = int(os.environ[env_key])
        if os.environ.get("MAAI_ALLOW_SPINNING") == "1":
            extra["mimi_onnx_allow_spinning"] = True
        if os.environ.get("MAAI_NEMOTRON_PRECISION"):
            extra["nemotron_onnx_precision"] = os.environ["MAAI_NEMOTRON_PRECISION"]
        chosen_size = size or os.environ.get("MAAI_SIZE", "medium")
        local_model = os.environ.get("MAAI_LOCAL_MODEL")
        if not local_model and chosen_size == "medium":
            default_medium = ROOT / "vendor" / "maai_models" / "vap_bc_type_v3_medium_jp.pt"
            if default_medium.is_file():
                local_model = str(default_medium)
        if local_model:
            extra["local_model"] = local_model
        self.chunk_user = MaaiInput.Chunk()
        self.chunk_system = MaaiInput.Chunk()
        self.model = maai.Maai(
            mode="bc_type",
            lang=lang,
            audio_ch1=self.chunk_user,
            audio_ch2=self.chunk_system,
            model_type=model_type,
            size=chosen_size,
            device=device or os.environ.get("MAAI_DEVICE", "cpu"),
            **extra,
        )
        self.model.start()

    def feed(self, samples) -> None:
        import numpy as np

        a = np.asarray(samples, dtype=np.float32)
        self.chunk_user.put_chunk(a)
        self.chunk_system.put_chunk(np.zeros_like(a))

    def poll(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        while True:
            try:
                result = self.model.result_dict_queue.get_nowait()
            except queue.Empty:
                break
            try:
                out.append(
                    self.model.interpret_bc_type(
                        result,
                        top_k=self._top_k,
                        timing_threshold=self._timing_threshold,
                    )
                )
            except Exception:
                continue
        return out

    def close(self) -> None:
        try:
            self.model.stop(wait=False)
        except Exception:
            pass

