from __future__ import annotations

import logging
import os
import queue
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
LOG = logging.getLogger(__name__)


def _round_list(values) -> list[float]:
    seq = values.tolist() if hasattr(values, "tolist") else list(values)
    return [round(float(x), 4) for x in seq]


def _snapshot_subscribers(chunk):
    queues = getattr(chunk, "_subscriber_queues", None)
    if queues is None:
        return None
    lock = getattr(chunk, "_lock", None)
    if lock is not None:
        with lock:
            return list(queues)
    return list(queues)


def _restore_subscribers(chunk, snapshot) -> None:
    if snapshot is None:
        return
    queues = getattr(chunk, "_subscriber_queues", None)
    if queues is None:
        return
    try:
        lock = getattr(chunk, "_lock", None)
        if lock is not None:
            with lock:
                queues[:] = snapshot
        else:
            queues[:] = snapshot
    except Exception:
        pass


def _extract_signals(result: dict[str, Any]) -> dict[str, Any]:
    vap = result.get("vap") or {}
    nod = result.get("nod") or {}
    return {
        "vap": {
            "p_now": _round_list(vap.get("p_now", [])),
            "p_future": _round_list(vap.get("p_future", [])),
            "vad": _round_list(vap.get("vad", [])),
        },
        "nod": {
            k: round(float(nod.get(k, 0.0)), 4)
            for k in ("p_bc", "p_nod_short", "p_nod_long", "p_nod_long_p")
        },
    }


class BcGate:
    """Server-side backchannel gate: listening + user speaking + cooldown."""

    def __init__(
        self,
        cooldown_sec: float = 0.7,
        speech_window_sec: float = 0.8,
        min_speech_sec: float = 1.0,
    ):
        self.cooldown_sec = float(cooldown_sec)
        self.speech_window_sec = float(speech_window_sec)
        self.min_speech_sec = float(min_speech_sec)

    def should_emit(
        self,
        *,
        state: str,
        now: float,
        last_bc_time: float | None,
        last_voice_time: float | None,
        should_backchannel: bool,
        speech_onset_time: float | None = None,
    ) -> bool:
        if not should_backchannel or state != "listening":
            return False
        if speech_onset_time is None or (now - speech_onset_time) + 1e-9 < self.min_speech_sec:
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
        timing_threshold: float = 0.25,
        top_k: int = 2,
    ):
        torch_threads = int(os.environ.get("MAAI_TORCH_THREADS") or 2)
        os.environ.setdefault("OMP_NUM_THREADS", str(torch_threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(torch_threads))
        try:
            import torch

            torch.set_num_threads(torch_threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        except ImportError:
            pass
        import maai
        from maai import MaaiInput

        self._top_k = int(top_k)
        self._timing_threshold = float(timing_threshold)
        self._lock = threading.RLock()
        # Local copy of the Nemotron ONNX folder avoids ONNX Runtime's external-data
        # validation failure on Hugging Face cache symlinks on Windows.
        nemotron_dir = Path(
            os.environ.get("MAAI_NEMOTRON_DIR") or (ROOT / "vendor" / "maai_nemotron")
        )
        extra: dict[str, Any] = {}
        if (nemotron_dir / "ring_state.pt").is_file():
            extra["nemotron_onnx_dir"] = str(nemotron_dir)
        # Cap ONNX intra-op threads: MaaiMultiple loads several Mimi ONNX
        # sessions (one per v3 sub-model + one shared) and ONNX defaults to
        # every core per session, which starves the engine under concurrent
        # STT/TTS load on many-core machines.
        extra["mimi_onnx_cpu_intra_threads"] = int(os.environ.get("MAAI_MIMI_THREADS") or 2)
        extra["mimi_onnx_cpu_inter_threads"] = int(os.environ.get("MAAI_MIMI_INTER_THREADS") or 1)
        extra["nemotron_onnx_cpu_intra_threads"] = int(
            os.environ.get("MAAI_NEMOTRON_THREADS") or 2
        )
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
        self.chunk_user = MaaiInput.Chunk()
        self.chunk_system = MaaiInput.Chunk()
        self._combined = False
        self._bc_buf: list[dict[str, Any]] = []
        self._sig_buf: list[dict[str, Any]] = []
        if os.environ.get("MAAI_COMBINED", "1") == "1":
            models_dir = ROOT / "vendor" / "maai_models"
            bc_path = local_model or str(models_dir / "vap_bc_type_v3_medium_jp.pt")
            vap_path = os.environ.get("MAAI_VAP_MODEL") or str(models_dir / "vap_v3_medium_mc_jp.pt")
            nod_path = (
                os.environ.get("MAAI_NOD_MODEL")
                or str(models_dir / "vap-nod_mimi_state_dict_erica_12.5hz_20000msec.pt")
            )
            paths = (bc_path, vap_path, nod_path)
            missing = [p for p in paths if not Path(p).is_file()]
            if not missing:
                user_snapshot = _snapshot_subscribers(self.chunk_user)
                system_snapshot = _snapshot_subscribers(self.chunk_system)
                model = None
                try:
                    model = maai.MaaiMultiple(
                        configs=[
                            {
                                "mode": "bc_type",
                                "lang": lang,
                                "model_type": "ver3",
                                "size": "medium",
                                "label": "bc_type",
                                "local_model": bc_path,
                            },
                            {
                                "mode": "vap",
                                "lang": lang,
                                "model_type": "ver3",
                                "size": "medium",
                                "label": "vap",
                                "local_model": vap_path,
                            },
                            {
                                "mode": "nod",
                                "lang": lang,
                                "model_type": "normal-ver2",
                                "label": "nod",
                                "local_model": nod_path,
                            },
                        ],
                        audio_ch1=self.chunk_user,
                        audio_ch2=self.chunk_system,
                        frame_rate=12.5,
                        context_len_sec=20,
                        device=device or os.environ.get("MAAI_DEVICE", "cpu"),
                        **extra,
                    )
                    model.start()
                except Exception as exc:
                    if model is not None:
                        try:
                            model.stop(wait=False)
                        except Exception:
                            pass
                    _restore_subscribers(self.chunk_user, user_snapshot)
                    _restore_subscribers(self.chunk_system, system_snapshot)
                    LOG.warning(
                        "MaAI combined init failed, falling back to legacy: %s: %s",
                        type(exc).__name__,
                        exc,
                    )
                else:
                    self.model = model
                    self._combined = True
                    return
            else:
                LOG.warning("MaAI combined models missing, falling back to legacy: %s", missing)
        if local_model:
            extra["local_model"] = local_model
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

        with self._lock:
            a = np.asarray(samples, dtype=np.float32)
            self.chunk_user.put_chunk(a)
            self.chunk_system.put_chunk(np.zeros_like(a))

    def _drain(self) -> None:
        while True:
            try:
                result = self.model.result_dict_queue.get_nowait()
            except queue.Empty:
                break
            if self._combined:
                try:
                    self._sig_buf.append(_extract_signals(result))
                except Exception:
                    pass
            try:
                self._bc_buf.append(
                    self.model.interpret_bc_type(
                        result,
                        top_k=self._top_k,
                        timing_threshold=self._timing_threshold,
                    )
                )
            except Exception:
                continue

    def poll(self) -> list[dict[str, Any]]:
        with self._lock:
            self._drain()
            out = self._bc_buf
            self._bc_buf = []
            return out

    def poll_signals(self) -> list[dict[str, Any]]:
        if not self._combined:
            return []
        with self._lock:
            self._drain()
            out = self._sig_buf
            self._sig_buf = []
            return out

    def reset(self) -> None:
        # Reuse the loaded model across sessions: stop the worker, drop stale
        # results/buffers, then start() reinitializes threads and runtime state.
        with self._lock:
            self.model.stop(wait=True)
            worker = getattr(self.model, "_worker_thread", None)
            if worker is not None and worker.is_alive():
                raise RuntimeError("MaAI worker did not stop")
            while True:
                try:
                    self.model.result_dict_queue.get_nowait()
                except queue.Empty:
                    break
            self._bc_buf.clear()
            self._sig_buf.clear()
            self.model.start()

    def close(self) -> None:
        with self._lock:
            try:
                self.model.stop(wait=False)
            except Exception:
                pass

