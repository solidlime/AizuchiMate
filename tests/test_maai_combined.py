import os
import queue
import sys
import threading
import types

import numpy as np
import pytest

from aizuchi import maai_bc


class FakeChunk:
    def __init__(self):
        self.chunks = []

    def put_chunk(self, a):
        self.chunks.append(np.asarray(a).copy())


class FakeQueue:
    def __init__(self):
        self._q = queue.Queue()

    def get_nowait(self):
        return self._q.get_nowait()

    def put(self, item):
        self._q.put(item)


class FakeMaai:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.result_dict_queue = queue.Queue()
        self.started = False
        self.stopped = False
        FakeMaai.instances.append(self)

    def start(self):
        self.started = True

    def stop(self, wait=False):
        self.stopped = True

    def interpret_bc_type(self, result, top_k=2, timing_threshold=0.5):
        return {"should_backchannel": True, "predicted_code": "C1", "t": result.get("t"), "top_k": top_k}


class FakeMaaiMultiple:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.result_dict_queue = queue.Queue()
        self.started = False
        self.stopped = False
        FakeMaaiMultiple.instances.append(self)

    def start(self):
        self.started = True

    def stop(self, wait=False):
        self.stopped = True

    def interpret_bc_type(self, result, top_k=2, timing_threshold=0.5):
        return {
            "should_backchannel": True,
            "predicted_code": "C2",
            "t": result.get("t"),
            "top_k": top_k,
            "timing_threshold": timing_threshold,
        }


@pytest.fixture
def fake_maai(monkeypatch, tmp_path):
    FakeMaai.instances.clear()
    FakeMaaiMultiple.instances.clear()
    mod = types.ModuleType("maai")
    mi = types.SimpleNamespace(Chunk=FakeChunk)
    mod.MaaiInput = mi
    mod.Maai = FakeMaai
    mod.MaaiMultiple = FakeMaaiMultiple
    monkeypatch.setitem(sys.modules, "maai", mod)
    monkeypatch.delenv("MAAI_COMBINED", raising=False)
    monkeypatch.delenv("MAAI_SIZE", raising=False)
    monkeypatch.setenv("MAAI_DEVICE", "cpu")
    # hermetic: dummy model files in tmp_path (real vendor/*.pt are gitignored)
    models = {
        "MAAI_LOCAL_MODEL": "vap_bc_type_v3_medium_jp.pt",
        "MAAI_VAP_MODEL": "vap_v3_medium_mc_jp.pt",
        "MAAI_NOD_MODEL": "vap-nod_mimi_state_dict_erica_12.5hz_20000msec.pt",
    }
    for env_key, filename in models.items():
        p = tmp_path / filename
        p.write_bytes(b"dummy")
        monkeypatch.setenv(env_key, str(p))
    return mod


def _result(t=1.0):
    return {
        "t": t,
        "bc_type": {},
        "vap": {
            "p_now": np.array([0.123456, 0.5]),
            "p_future": np.array([0.25, 0.333333]),
            "vad": np.array([0.9, 0.1]),
        },
        "nod": {
            "p_bc": np.float32(0.111111),
            "p_nod_short": 0.222222,
            "p_nod_long": 0.333333,
            "p_nod_long_p": 0.0,
        },
    }


def test_combined_builds_three_configs(fake_maai, monkeypatch):
    monkeypatch.setenv("MAAI_COMBINED", "1")
    eng = maai_bc.MaaiBcEngine()
    assert len(FakeMaaiMultiple.instances) == 1
    assert not FakeMaai.instances
    m = eng.model
    assert m.started
    kw = m.kwargs
    assert kw["frame_rate"] == 12.5
    assert kw["context_len_sec"] == 20
    assert kw["device"] == "cpu"
    cfgs = kw["configs"]
    assert [c["mode"] for c in cfgs] == ["bc_type", "vap", "nod"]
    assert [c["model_type"] for c in cfgs] == ["ver3", "ver3", "normal-ver2"]
    assert [c["size"] for c in cfgs[:2]] == ["medium", "medium"]
    assert [c["label"] for c in cfgs] == ["bc_type", "vap", "nod"]
    assert cfgs[0]["local_model"].endswith("vap_bc_type_v3_medium_jp.pt")
    assert cfgs[1]["local_model"].endswith("vap_v3_medium_mc_jp.pt")
    assert cfgs[2]["local_model"].endswith("vap-nod_mimi_state_dict_erica_12.5hz_20000msec.pt")
    assert kw["audio_ch1"] is eng.chunk_user
    assert kw["audio_ch2"] is eng.chunk_system
    eng.close()
    assert m.stopped


def test_poll_and_poll_signals_consume_once_any_order(fake_maai, monkeypatch):
    monkeypatch.setenv("MAAI_COMBINED", "1")
    eng = maai_bc.MaaiBcEngine()
    m = eng.model
    m.result_dict_queue.put(_result(1.0))
    m.result_dict_queue.put(_result(2.0))

    # signals first
    sig1 = eng.poll_signals()
    assert [s["nod"]["p_bc"] for s in sig1] == [0.1111, 0.1111]
    assert sig1[0]["vap"]["p_now"] == [0.1235, 0.5]
    assert sig1[0]["vap"]["p_future"] == [0.25, 0.3333]
    assert sig1[0]["vap"]["vad"] == [0.9, 0.1]
    assert sig1[0]["nod"] == {
        "p_bc": 0.1111,
        "p_nod_short": 0.2222,
        "p_nod_long": 0.3333,
        "p_nod_long_p": 0.0,
    }
    assert all(isinstance(x, float) for x in sig1[0]["vap"]["p_now"])
    assert eng.poll_signals() == []
    bc = eng.poll()
    assert [b["t"] for b in bc] == [1.0, 2.0]
    assert eng.poll() == []

    # poll first
    m.result_dict_queue.put(_result(3.0))
    bc2 = eng.poll()
    assert [b["t"] for b in bc2] == [3.0]
    sig2 = eng.poll_signals()
    assert len(sig2) == 1 and sig2[0]["nod"]["p_nod_long"] == 0.3333


def test_combined_zero_uses_legacy_maai(fake_maai, monkeypatch):
    monkeypatch.setenv("MAAI_COMBINED", "0")
    eng = maai_bc.MaaiBcEngine()
    assert len(FakeMaai.instances) == 1
    assert not FakeMaaiMultiple.instances
    assert FakeMaai.instances[0].kwargs["mode"] == "bc_type"
    assert eng.poll_signals() == []
    eng.model.result_dict_queue.put(_result(1.0))
    assert [b["t"] for b in eng.poll()] == [1.0]


def test_missing_required_file_falls_back_to_legacy(fake_maai, monkeypatch):
    monkeypatch.setenv("MAAI_COMBINED", "1")
    monkeypatch.setenv("MAAI_NOD_MODEL", "C:/does/not/exist/nod.pt")
    eng = maai_bc.MaaiBcEngine()
    assert len(FakeMaai.instances) == 1
    assert not FakeMaaiMultiple.instances
    assert FakeMaai.instances[0].kwargs["mode"] == "bc_type"
    assert eng.poll_signals() == []


def test_default_is_combined_with_capped_threads(fake_maai):
    eng = maai_bc.MaaiBcEngine()
    assert len(FakeMaaiMultiple.instances) == 1
    assert not FakeMaai.instances
    kw = FakeMaaiMultiple.instances[0].kwargs
    assert [c["mode"] for c in kw["configs"]] == ["bc_type", "vap", "nod"]
    assert kw["mimi_onnx_cpu_intra_threads"] == 2
    assert kw["nemotron_onnx_cpu_intra_threads"] == 2
    eng.close()


def test_combined_zero_uses_legacy_with_capped_threads(fake_maai, monkeypatch):
    monkeypatch.setenv("MAAI_COMBINED", "0")
    eng = maai_bc.MaaiBcEngine()
    assert len(FakeMaai.instances) == 1
    assert not FakeMaaiMultiple.instances
    kw = FakeMaai.instances[0].kwargs
    assert kw["mode"] == "bc_type"
    assert kw["mimi_onnx_cpu_intra_threads"] == 2
    assert kw["nemotron_onnx_cpu_intra_threads"] == 2
    eng.close()


def test_combined_init_failure_falls_back_to_legacy(fake_maai, monkeypatch):
    class BoomMultiple:
        def __init__(self, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(fake_maai, "MaaiMultiple", BoomMultiple)
    eng = maai_bc.MaaiBcEngine()
    assert len(FakeMaai.instances) == 1
    assert FakeMaai.instances[0].kwargs["mode"] == "bc_type"
    assert eng.poll_signals() == []
    eng.close()


def test_torch_threads_capped(fake_maai, monkeypatch):
    calls = []
    fake_torch = types.SimpleNamespace(
        set_num_threads=lambda n: calls.append(("num", n)),
        set_num_interop_threads=lambda n: calls.append(("inter", n)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delenv("MAAI_TORCH_THREADS", raising=False)
    monkeypatch.delenv("MAAI_COMBINED", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    eng = maai_bc.MaaiBcEngine()
    assert ("num", 2) in calls
    assert ("inter", 1) in calls
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["MKL_NUM_THREADS"] == "2"
    eng.close()


class SubscribingChunk(FakeChunk):
    def __init__(self):
        super().__init__()
        self._subscriber_queues = []
        self._lock = threading.Lock()

    def subscribe(self):
        q = queue.Queue()
        with self._lock:
            self._subscriber_queues.append(q)
        return q

    def put_chunk(self, a):
        super().put_chunk(a)
        with self._lock:
            queues = list(self._subscriber_queues)
        for q in queues:
            q.put(list(a))


@pytest.mark.parametrize(
    "error_type,message",
    [
        (RuntimeError, "second sub-model load failed"),
        (
            ValueError,
            "All sub-models must use the same frame. v3 models run at 12.5 Hz; "
            "combine them with 12.5 Hz models only (model_type='normal-ver2').",
        ),
    ],
)
def test_combined_failure_paths_release_orphan_subscriptions(
    fake_maai, monkeypatch, error_type, message
):
    monkeypatch.setattr(fake_maai.MaaiInput, "Chunk", SubscribingChunk)
    orphans = []

    class FailingMultiple:
        def __init__(self, **kwargs):
            orphans.append(kwargs["audio_ch1"].subscribe())
            orphans.append(kwargs["audio_ch2"].subscribe())
            orphans.append(kwargs["audio_ch1"].subscribe())
            orphans.append(kwargs["audio_ch2"].subscribe())
            raise error_type(message)

    monkeypatch.setattr(fake_maai, "MaaiMultiple", FailingMultiple)
    eng = maai_bc.MaaiBcEngine()
    assert len(FakeMaai.instances) == 1
    assert eng.chunk_user._subscriber_queues == []
    assert eng.chunk_system._subscriber_queues == []
    for _ in range(5):
        eng.feed(np.zeros(160, dtype=np.float32))
    assert all(q.empty() for q in orphans)
    eng.close()


def test_combined_start_failure_stops_and_releases_subscriptions(fake_maai, monkeypatch):
    monkeypatch.setattr(fake_maai.MaaiInput, "Chunk", SubscribingChunk)
    orphans = []
    started = []

    class StartFailMultiple:
        def __init__(self, **kwargs):
            orphans.append(kwargs["audio_ch1"].subscribe())
            orphans.append(kwargs["audio_ch2"].subscribe())
            self.stopped = False
            started.append(self)

        def start(self):
            raise RuntimeError("start failed")

        def stop(self, wait=False):
            self.stopped = True

    monkeypatch.setattr(fake_maai, "MaaiMultiple", StartFailMultiple)
    eng = maai_bc.MaaiBcEngine()
    assert len(FakeMaai.instances) == 1
    assert started[0].stopped is True
    assert eng.chunk_user._subscriber_queues == []
    assert eng.chunk_system._subscriber_queues == []
    for _ in range(5):
        eng.feed(np.zeros(160, dtype=np.float32))
    assert all(q.empty() for q in orphans)
    eng.close()
