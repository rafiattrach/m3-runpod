from types import SimpleNamespace

from m3_runpod.agent import TOOL_RESULT_LIMIT, _tool_text


def _result(*texts, data=None):
    blocks = [SimpleNamespace(text=t) for t in texts]
    return SimpleNamespace(content=blocks, data=data)


def test_joins_text_blocks():
    assert _tool_text(_result("a", "b")) == "a\nb"


def test_skips_blocks_without_text():
    result = SimpleNamespace(content=[SimpleNamespace(text=None), SimpleNamespace(text="x")])
    assert _tool_text(result) == "x"


def test_falls_back_to_data():
    assert _tool_text(SimpleNamespace(content=[], data=42)) == "42"


def test_empty():
    assert _tool_text(SimpleNamespace(content=None, data="")) == "(empty)"


def test_short_text_unchanged():
    text = "x" * TOOL_RESULT_LIMIT
    assert _tool_text(_result(text)) == text


def test_long_text_truncated():
    text = "y" * (TOOL_RESULT_LIMIT + 500)
    out = _tool_text(_result(text))
    assert out.startswith("y" * TOOL_RESULT_LIMIT)
    assert out.endswith(f"(truncated, {len(text)} chars total)")
    assert len(out) < len(text)
