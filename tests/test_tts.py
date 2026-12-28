import queue
from types import SimpleNamespace

from aizuchi.tts import IrodoriTts


def test_reader_puts_none_into_its_own_queue_not_new_one():
    tts = IrodoriTts.__new__(IrodoriTts)
    old_q = queue.Queue()
    new_q = queue.Queue()
    tts._lines = new_q
    proc = SimpleNamespace(stdout=iter(["hello\n"]))
    tts._reader(proc, old_q)
    assert old_q.get_nowait() == "hello\n"
    assert old_q.get_nowait() is None
    assert new_q.empty()
