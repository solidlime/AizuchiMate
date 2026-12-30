"""Voice model registry and reference-audio voice generation.

Persistent state: data/voices/index.json (atomic writes) and generated
*.voice.gguf files under data/voices/ (override dir via AIZUCHI_VOICES_DIR).
Index schema:
  {"active": "herta", "voices": {"herta": {id,label,type,path,created_at,size,...}, ...}}
2ch reference WAVs are downmixed to a temp mono WAV and passed to speech.cpp.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
LOG = logging.getLogger(__name__)
JST = timezone(timedelta(hours=9))

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
RESERVED_IDS = frozenset({"herta"})
DEFAULT_VOICE_ID = "herta"
DEFAULT_MODEL = "irodori-tts-v5-mf:q8_0"

MIN_REF_SEC = 0.5
MAX_REF_SEC = 120.0
MAX_TOTAL_REF_SEC = 120.0
MAX_WAV_BYTES = 100 * 1024 * 1024
STDERR_TAIL = 400

_run = subprocess.run
_lock = threading.Lock()


class VoiceExistsError(ValueError):
    """Raised when generating a voice whose id already exists (replace=False)."""


def _now() -> str:
    return datetime.now(JST).isoformat(timespec="seconds")


def _voices_dir() -> Path:
    env = os.environ.get("AIZUCHI_VOICES_DIR")
    return Path(env) if env else ROOT / "data" / "voices"


def _index_path() -> Path:
    return _voices_dir() / "index.json"


def _herta_wav() -> Path:
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData/Local")
    return Path(local) / "speech.cpp" / "models" / "herta.wav"


def _builtin_voice() -> dict:
    path = _herta_wav()
    exists = path.is_file()
    return {
        "id": DEFAULT_VOICE_ID,
        "label": "ヘルタ",
        "type": "builtin-wav",
        "path": str(path),
        "created_at": None,
        "size": path.stat().st_size if exists else None,
    }


def _default_index() -> dict:
    return {"active": DEFAULT_VOICE_ID, "voices": {DEFAULT_VOICE_ID: _builtin_voice()}}


def _load_index() -> dict:
    path = _index_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _default_index()
    except (OSError, ValueError) as exc:
        LOG.warning("voices index unreadable, using empty index: %s", exc)
        return _default_index()
    if not isinstance(raw, dict) or not isinstance(raw.get("voices"), dict):
        LOG.warning("voices index malformed, using empty index: %s", path)
        return _default_index()
    voices_map = {}
    for vid, entry in raw["voices"].items():
        if not isinstance(entry, dict):
            continue
        eid = entry.get("id") or vid
        if not isinstance(eid, str) or not eid:
            continue
        epath = entry.get("path")
        if not isinstance(epath, str) or not epath:
            continue
        clean = dict(entry)
        clean["id"] = eid
        clean["path"] = epath
        voices_map[eid] = clean
    active = raw.get("active")
    if not isinstance(active, str) or not active:
        active = DEFAULT_VOICE_ID
    index = {"active": active, "voices": voices_map}
    index["voices"][DEFAULT_VOICE_ID] = _builtin_voice()
    return index


def _save_index(index: dict) -> None:
    path = _index_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(index, ensure_ascii=False, indent=1)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _public(voice: dict) -> dict:
    path_raw = voice.get("path")
    path = Path(path_raw) if isinstance(path_raw, str) and path_raw else None
    exists = bool(path is not None and path.is_file())
    vid = str(voice.get("id") or "")
    label = str(voice.get("label") or vid)
    vtype = str(voice.get("type") or "gguf")
    return {
        "id": vid,
        "label": label,
        "type": vtype,
        "path": str(path) if path is not None else "",
        "available": exists,
        "size": path.stat().st_size if exists and path is not None else voice.get("size"),
        "created_at": voice.get("created_at"),
    }


def list_voices() -> list[dict]:
    with _lock:
        index = _load_index()
    items = [_public(v) for v in index["voices"].values() if isinstance(v, dict) and v.get("id")]
    items.sort(key=lambda v: (v["id"] != DEFAULT_VOICE_ID, v["id"]))
    return items


def get_active_voice() -> dict:
    with _lock:
        index = _load_index()
    voice = index["voices"].get(index.get("active"))
    if not isinstance(voice, dict):
        voice = index["voices"][DEFAULT_VOICE_ID]
    return _public(voice)


def set_active_voice(voice_id: str) -> dict:
    with _lock:
        index = _load_index()
        voice = index["voices"].get(voice_id)
        if not isinstance(voice, dict):
            raise ValueError(f"不明な音声IDです: {voice_id}")
        if voice.get("type") != "builtin-wav" and not Path(voice.get("path") or "").is_file():
            raise ValueError(f"音声ファイルが見つかりません: {voice_id}")
        index["active"] = voice_id
        _save_index(index)
        return _public(voice)


def validate_voice_id(name: str) -> str:
    if not isinstance(name, str) or not _ID_RE.match(name):
        raise ValueError("音声IDは英小文字・数字・_・-（1〜32文字、先頭は英数字）で指定してください")
    if name in RESERVED_IDS:
        raise ValueError(f"予約済みの音声IDです: {name}")
    return name


def _validate_reference_wavs(paths: list[Path | str], *, keep_downmix: bool) -> list[dict]:
    if not paths:
        raise ValueError("参照音声が指定されていません")
    infos: list[dict] = []
    tmp_files: list[Path] = []
    total = 0.0
    try:
        for raw in paths:
            src = Path(raw)
            if not src.is_file():
                raise ValueError(f"参照音声が見つかりません: {src}")
            size = src.stat().st_size
            if size == 0:
                raise ValueError(f"参照音声が空です: {src.name}")
            if size > MAX_WAV_BYTES:
                raise ValueError(f"参照音声が大きすぎます（上限100MB）: {src.name}")
            try:
                info = sf.info(str(src))
            except Exception as exc:
                raise ValueError(f"参照音声を読み込めません（WAV以外は不可）: {src.name} ({exc})") from exc
            if info.format != "WAV":
                raise ValueError(f"参照音声はWAV形式のみ対応です: {src.name}")
            if info.channels not in (1, 2):
                raise ValueError(f"参照音声はモノラルまたはステレオのみ対応です: {src.name}")
            duration = info.frames / float(info.samplerate)
            if duration < MIN_REF_SEC:
                raise ValueError(f"参照音声が短すぎます（{MIN_REF_SEC}秒以上）: {src.name}")
            if duration > MAX_REF_SEC:
                raise ValueError(f"参照音声が長すぎます（{MAX_REF_SEC:g}秒以下）: {src.name}")
            total += duration
            if total > MAX_TOTAL_REF_SEC:
                raise ValueError(f"参照音声の合計が長すぎます（{MAX_TOTAL_REF_SEC:g}秒以下）")
            effective = src
            downmixed = False
            if info.channels == 2:
                data, sr = sf.read(str(src), always_2d=True)
                fd, tmp_name = tempfile.mkstemp(prefix="aizuchi_ref_", suffix=".wav")
                os.close(fd)
                tmp_files.append(Path(tmp_name))
                sf.write(tmp_name, data.mean(axis=1), sr, subtype="PCM_16")
                effective = Path(tmp_name)
                downmixed = True
            infos.append({
                "source": str(src),
                "path": str(effective),
                "channels": info.channels,
                "samplerate": info.samplerate,
                "duration_sec": round(duration, 3),
                "downmixed": downmixed,
            })
        return infos
    except Exception:
        for p in tmp_files:
            try:
                p.unlink()
            except OSError:
                pass
        raise
    finally:
        if not keep_downmix:
            for p in tmp_files:
                try:
                    p.unlink()
                except OSError:
                    pass


def validate_reference_wavs(paths: list[Path | str]) -> list[dict]:
    return _validate_reference_wavs(paths, keep_downmix=False)


def _resolve_bin() -> str:
    local = os.environ.get("LOCALAPPDATA", "")
    known = Path(local) / "Programs" / "speech.cpp" / "current" / "speech.exe" if local else None
    return (
        os.environ.get("SPEECH_CPP_BIN")
        or shutil.which("speech")
        or (str(known) if known and known.is_file() else "")
    )


def voice_gen_available() -> tuple[bool, str]:
    binary = _resolve_bin()
    if not binary:
        return False, "speech コマンドが見つかりません（speech.cpp を導入するか SPEECH_CPP_BIN を設定してください）"
    if not Path(binary).is_file():
        return False, f"speech バイナリが見つかりません: {binary}"
    return True, binary


def _stderr_tail(err: str | bytes | None) -> str:
    if err is None:
        return ""
    if isinstance(err, bytes):
        err = err.decode("utf-8", errors="replace")
    err = err.strip()
    return err[-STDERR_TAIL:]


def generate_voice(
    name: str,
    wav_paths: list[Path | str],
    *,
    label: str | None = None,
    model: str | None = None,
    replace: bool = False,
    timeout_sec: int = 300,
) -> dict:
    validate_voice_id(name)
    infos = _validate_reference_wavs(wav_paths, keep_downmix=True)
    tmp_files = [Path(i["path"]) for i in infos if i["downmixed"]]
    voices_dir = _voices_dir()
    final_path = voices_dir / f"{name}.voice.gguf"
    voices_dir.mkdir(parents=True, exist_ok=True)
    tmp_out: Path | None = None
    model_name = model or os.environ.get("VOICE_GEN_MODEL") or DEFAULT_MODEL
    try:
        voices_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(voices_dir), prefix=f".{name}.", suffix=".tmp.gguf")
        os.close(fd)
        tmp_out = Path(tmp_name)
        try:
            tmp_out.unlink()
        except OSError:
            pass
        with _lock:
            index = _load_index()
            if name in index["voices"] and not replace:
                raise VoiceExistsError(f"同名の音声が既に存在します: {name}")
        binary = _resolve_bin() or "speech"
        cmd = [
            binary, "voice", model_name,
            *[i["path"] for i in infos],
            str(tmp_out),
            "--device", "cpu", "--threads", "4",
        ]
        try:
            proc = _run(cmd, capture_output=True, text=True, timeout=timeout_sec, shell=False)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"音声生成がタイムアウトしました（{timeout_sec}秒）: {_stderr_tail(exc.stderr)}") from exc
        except OSError as exc:
            raise RuntimeError(f"speech コマンドを実行できません: {exc}") from exc
        if proc.returncode != 0:
            raise RuntimeError(f"音声生成に失敗しました（exit={proc.returncode}）: {_stderr_tail(proc.stderr)}")
        if tmp_out is None or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
            raise RuntimeError("音声生成に失敗しました: 出力ファイルが作られませんでした")
        with _lock:
            index = _load_index()
            if name in index["voices"] and not replace:
                raise VoiceExistsError(f"同名の音声が既に存在します: {name}")
            assert tmp_out is not None
            os.replace(tmp_out, final_path)
            entry = {
                "id": name,
                "label": label or name,
                "type": "gguf",
                "path": str(final_path),
                "created_at": _now(),
                "size": final_path.stat().st_size,
                "source_wav_count": len(infos),
                "model": model_name,
            }
            index["voices"][name] = entry
            _save_index(index)
            return _public(entry)
    finally:
        for p in tmp_files:
            try:
                p.unlink()
            except OSError:
                pass
        try:
            if tmp_out is not None and tmp_out.exists():
                tmp_out.unlink()
        except OSError:
            pass


def voice_worker_spec(voice: dict) -> tuple[str, str]:
    return voice["id"], voice["path"]
