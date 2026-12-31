from speech_to_text.engines import Segment
from speech_to_text.export import to_srt, to_text


def test_srt_has_numbered_cues_with_times():
    srt = to_srt([Segment(0.5, 2, "hello there"), Segment(3661.25, 3662, "আবার দেখা হবে")])
    assert srt == (
        "1\n00:00:00,500 --> 00:00:02,000\nhello there\n"
        "\n2\n01:01:01,250 --> 01:01:02,000\nআবার দেখা হবে\n"
    )


def test_long_segments_become_several_cues_without_losing_words():
    words = [f"word{i}" for i in range(30)]
    srt = to_srt([Segment(10, 40, " ".join(words))])
    assert srt.count("-->") == 3
    assert "00:00:10,000 --> 00:00:22,000" in srt
    assert "--> 00:00:40,000" in srt
    assert [word for word in srt.split() if word.startswith("word")] == words


def test_text_has_one_line_per_segment():
    assert to_text([Segment(0, 1, "one"), Segment(1, 2, "two")]) == "one\ntwo\n"
