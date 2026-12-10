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
