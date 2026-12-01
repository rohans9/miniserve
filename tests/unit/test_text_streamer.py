from collections.abc import Sequence

from miniserve.api.text import TextStreamer


def chars(tokens: Sequence[int]) -> str:
    return "".join(chr(t) for t in tokens)


def feed(streamer: TextStreamer, text: str) -> str:
    return "".join(streamer.push(ord(c)) for c in text) + streamer.flush()


def test_without_stop_strings_text_streams_through() -> None:
    assert feed(TextStreamer(chars), "hello world") == "hello world"


def test_cuts_at_stop_string() -> None:
    s = TextStreamer(chars, ["END"])
    assert feed(s, "abc END def") == "abc "
    assert s.stopped
    assert s.text == "abc "


def test_partial_stop_prefix_is_held_back_then_released() -> None:
    s = TextStreamer(chars, ["STOP"])
    assert s.push(ord("a")) == "a"
    assert s.push(ord("S")) == ""  # could become STOP
    assert s.push(ord("T")) == ""
    assert s.push(ord("x")) == "STx"  # it did not


def test_incomplete_character_is_not_emitted_early() -> None:
    def detok(tokens: Sequence[int]) -> str:
        return "".join("\ufffd" if t == 0 else chr(t) for t in tokens)

    s = TextStreamer(detok)
    assert s.push(ord("a")) == "a"
    assert s.push(0) == ""
    assert s.flush() == "\ufffd"


def test_nothing_after_stop() -> None:
    s = TextStreamer(chars, ["b"])
    assert feed(s, "ab") == "a"
    assert s.push(ord("c")) == ""
