from speech_to_text.engines import Segment
from speech_to_text.history import History


def test_transcripts_survive_a_restart(tmp_path):
    path = tmp_path / "new folder" / "history.db"
    segments = [Segment(0, 1.5, "আমার সোনার বাংলা"), Segment(2, 3, 'it\'s "quoted"; DROP TABLE')]
    id = History(path).save(segments, "bn")

    history = History(path)
    assert history.load(id) == segments
    (entry,) = history.entries()
    assert (entry.id, entry.language) == (id, "bn")
    assert entry.title.startswith("আমার সোনার বাংলা")


def test_newest_first_and_delete(tmp_path):
    history = History(tmp_path / "history.db")
    first = history.save([Segment(0, 1, "first")], "en")
    second = history.save([Segment(0, 1, "second")], "en", title="Named")
    assert [entry.title for entry in history.entries()] == ["Named", "first"]
    history.delete(second)
    assert [entry.id for entry in history.entries()] == [first]
    assert history.load(second) == []
