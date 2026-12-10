# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0.

import pytest

from robots.yam.tasks import matches_key_press


@pytest.mark.parametrize(
    "edges,matched",
    [
        ([(38, 1), (38, 0)], True),
        ([], False),
        ([(38, 1)], False),
        ([(46, 1), (46, 0)], False),
        ([(38, 1), (38, 2), (38, 0)], False),
        ([(38, 1), (38, 0), (38, 1), (38, 0)], False),
        ([(38, 1), (46, 1), (38, 0), (46, 0)], False),
    ],
)
def test_matches_key_press(edges, matched):
    events = [{"code": code, "value": value} for code, value in edges]
    assert matches_key_press(38, events) is matched


def test_color_scoring_requires_all_three():
    from robots.yam.tasks import sort_verdict

    assert (
        sort_verdict('{"pink":"IN","blue":"IN","green":"IN"}')["outcome"] == "verified"
    )
    assert (
        sort_verdict('{"pink":"IN","blue":"OUT","green":"IN"}')["outcome"]
        == "misplaced"
    )
    for text in (
        '{"pink":"IN"}',
        "no result",
        '{"pink":"IN","blue":"UNKNOWN","green":"IN"}',
    ):
        assert sort_verdict(text)["outcome"] == "unknown"


def test_lento_checks_the_entire_device_queue():
    import os
    import struct

    from robots.yam.tasks import LENTO_KEY_CODES, lento_verdict, read_lento_events

    reader, writer = os.pipe()
    try:
        os.set_blocking(reader, False)
        edges = [(code, edge) for code in LENTO_KEY_CODES for edge in (1, 0)]
        os.write(
            writer, b"".join(struct.pack("@llHHi", 0, 0, 1, *pair) for pair in edges)
        )
        events = read_lento_events(reader)
        assert lento_verdict(events)["outcome"] == "verified"
        events.insert(6, {"code": 57, "value": 1})
        assert lento_verdict(events)["outcome"] == "mismatch"
        assert lento_verdict([])["outcome"] == "mismatch"
        os.write(writer, struct.pack("@llHHi", 0, 0, 0, 3, 0))
        with pytest.raises(OSError, match="overflow"):
            read_lento_events(reader)
    finally:
        os.close(reader)
        os.close(writer)


def test_final_wrist_verdict_once_after_three_releases(
    toolkit_factory, client, ready_client, monkeypatch
):
    from unittest.mock import Mock

    from robots.yam.toolkit import YamToolkit
    from rpent.tools import ToolResult

    client.server_meta["task_id"] = 3
    toolkit = toolkit_factory()
    toolkit._observation_gateway = "test"
    inspect = Mock(
        return_value=ToolResult(
            data={
                "observation": '{"pink":"IN","green":"IN","blue":"IN"}',
                "sha256": "sample",
            }
        )
    )
    monkeypatch.setattr(YamToolkit, "inspect_wrist", inspect)
    early = toolkit.execute_tool("verify_sorted_blocks", {})
    assert not inspect.called
    assert "three completed" in str(early.data)
    for _ in range(3):
        toolkit.execute_tool("release", {"arm": "right"})
    a = toolkit.execute_tool("verify_sorted_blocks", {})
    b = toolkit.execute_tool("verify_sorted_blocks", {})
    assert a.data["demo_result"]["outcome"] == "verified"
    assert b.data["demo_result"] == a.data["demo_result"]
    assert inspect.call_count == 1
    assert not toolkit.solved()


def test_keyboard_demo_records_one_window(
    toolkit_factory, client, ready_client, tmp_path
):
    import os
    import struct

    from robots.yam.tasks import LENTO_KEY_CODES

    client.server_meta["task_id"] = 4
    toolkit = toolkit_factory()
    reader, writer = os.pipe()
    try:
        site = tmp_path / "keyboard.yaml"
        site.write_text(f"demo_keyboard_device: /proc/self/fd/{reader}\n")
        toolkit._operator_config_path = site
        begin = toolkit.execute_tool("keyboard_feedback", {"phase": "begin"})
        assert begin.data["demo_result"]["outcome"] == "listening"
        for code in LENTO_KEY_CODES:
            for edge in (1, 0):
                os.write(writer, struct.pack("@llHHi", 0, 0, 1, code, edge))
        result = toolkit.execute_tool("keyboard_feedback", {"phase": "finish"})
        assert result.data["demo_result"]["outcome"] == "verified"
        assert toolkit._keyboard_fd is None
        assert not toolkit.solved()
    finally:
        os.close(reader)
        os.close(writer)
