# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline tests for masking the SO-101 policy image with SAM3."""

from __future__ import annotations

import numpy as np
import pytest

from robots.so101 import policy_mask as sam3_mask


class FakeSam3:
    """Finds every prompt in the given set, in one fixed region of the frame."""

    def __init__(self, found):
        self.found = found
        self.calls: list[tuple[str | None, tuple[int, int] | None]] = []

    def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
        from types import SimpleNamespace

        self.calls.append((text_prompt, None if point is None else tuple(point)))
        mask = np.zeros(frame.shape[:2], dtype=bool)
        mask[:, 80:320] = True
        ok = text_prompt is None or text_prompt in self.found
        return SimpleNamespace(
            found=ok,
            score=0.9 if ok else None,
            mask=mask if ok else None,
            reason="none",
        )


class FrameEnv:
    """A wrist camera that always returns the same frame shape."""

    def get_raw_frames(self):
        return {"wrist_1": np.zeros((480, 640, 3), dtype=np.uint8)}


def test_keep_only_fills_the_background_with_the_table_surface():
    image = np.full((128, 128, 3), 200, dtype=np.uint8)
    image[:, :64] = (10, 20, 30)  # the kept object
    keep = np.zeros((480, 640), dtype=bool)
    keep[:, 80 : 80 + 240] = True  # its left half, at the policy resolution

    out = sam3_mask.mask_policy_image(image, keep)

    assert (out[:, :64] == (10, 20, 30)).all()  # the object is untouched
    assert np.allclose(out[:, 80:], 200, atol=3)  # the rest reads as table


def test_the_keep_only_fill_follows_the_removed_area_not_one_outlier():
    image = np.full((128, 128, 3), 90, dtype=np.uint8)
    image[:16, 100:] = 10  # an outlier among the removed pixels
    keep = np.zeros((480, 640), dtype=bool)
    keep[:, 80:200] = True

    out = sam3_mask.mask_policy_image(image, keep)

    # Most of the replaced area is table, so the fill stays in that range even
    # though a few replaced pixels are far darker.
    background = out[32:, 64:].astype(float)
    assert 60 < background.mean() < 110


def test_the_masker_falls_back_to_the_full_image_when_nothing_is_found():
    observation = {"main_images": np.full((128, 128, 3), 7, dtype=np.uint8)}
    sam3 = FakeSam3(found=())
    masker = sam3_mask.PolicyMasker(
        sam3, FrameEnv(), [(430, 240)], prompts=["small blue box"]
    )
    masker.set_prompts(["small blue box"], hide=["another object"])
    assert masker(observation) is observation
    assert masker.misses == 1
    assert [call[0] for call in sam3.calls] == ["small blue box", "another object"]


def test_the_masker_leaves_the_image_alone_when_keep_only_has_no_target():
    observation = {"main_images": np.full((128, 128, 3), 7, dtype=np.uint8)}
    sam3 = FakeSam3(found=("large orange box",))
    masker = sam3_mask.PolicyMasker(sam3, FrameEnv(), [(430, 240)])
    masker.set_prompts(["small blue box"], hide=["large orange box"], keep_only=True)
    assert masker(observation) is observation
    assert (masker.masked, masker.unmasked) == (0, 1)
    assert "small blue box" in [call[0] for call in sam3.calls]


def test_set_policy_target_names_the_prompts_and_reports_what_was_found(tmp_path):
    masker = sam3_mask.PolicyMasker(
        FakeSam3(found=("yellow box",)), FrameEnv(), [(430, 240)]
    )
    masker.dump_dir = tmp_path
    assert not masker.ready

    result = sam3_mask.set_policy_target("yellow box", "blue box", masker=masker).data

    assert masker.ready
    assert result["target"]["found"] is True
    assert result["container"]["found"] is False
    assert (tmp_path / "latest.png").exists()


def test_set_policy_target_rejects_an_empty_target():
    masker = sam3_mask.PolicyMasker(FakeSam3(found=()), FrameEnv(), [(430, 240)])
    with pytest.raises(ValueError, match="target"):
        sam3_mask.set_policy_target("  ", masker=masker)


class HidingSam3(FakeSam3):
    """Finds the target everywhere in the left columns and a part inside it."""

    def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
        from types import SimpleNamespace

        mask = np.zeros(frame.shape[:2], dtype=bool)
        if point is not None:
            mask[:, 500:520] = True  # the gripper, away from the target
        elif text_prompt != "metal shaft":
            return super().segment(frame, text_prompt=text_prompt)
        else:
            mask[:, 80:160] = True
        return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")


def test_a_hidden_part_is_removed_from_what_the_policy_sees():
    image = np.full((128, 128, 3), 7, dtype=np.uint8)
    image[:, :64] = 50  # the target, native columns 80-320
    image[:, :21] = 70  # its shaft, native columns 80-160
    masker = sam3_mask.PolicyMasker(
        HidingSam3(found=("red screwdriver",)), FrameEnv(), [(430, 240)]
    )
    masker.set_prompts(["red screwdriver"], hide_parts=["metal shaft"])

    out = masker({"main_images": image})["main_images"]

    assert not (out[:, :19] == 70).any()  # the shaft is gone
    assert (out[:, 30:60] == 50).all()  # the handle stays as it was


def test_paint_hidden_fills_the_hole_from_the_table_around_it():
    image = np.full((128, 128, 3), 90, dtype=np.uint8)
    image[:, :21] = (200, 10, 10)  # the object to hide
    hidden = np.zeros((128, 128), dtype=bool)
    hidden[:, :21] = True

    out = sam3_mask.paint_hidden(image, hidden)

    assert np.allclose(out[:, :18], 90, atol=3)  # the hole reads as table
    assert np.allclose(out[:, 40:], 90, atol=1)
    assert sam3_mask.paint_hidden(image, np.zeros_like(hidden)) is image


def test_set_policy_target_accepts_several_hide_items(tmp_path):
    masker = sam3_mask.PolicyMasker(
        FakeSam3(found=("red screwdriver",)), FrameEnv(), [(430, 240)]
    )
    masker.dump_dir = tmp_path

    sam3_mask.set_policy_target(
        "red screwdriver",
        "orange container",
        hide=["metal shaft", "yellow container"],
        masker=masker,
    )

    assert masker._hide == ["metal shaft", "yellow container"]

    sam3_mask.set_policy_target("red screwdriver", hide="metal shaft", masker=masker)
    assert masker._hide == ["metal shaft"]


def _observation_with(left=90, hidden_cols=None, target_cols=None):
    image = np.full((128, 128, 3), left, dtype=np.uint8)
    if hidden_cols:
        image[:, hidden_cols[0] : hidden_cols[1]] = 200
    if target_cols:
        image[:, target_cols[0] : target_cols[1]] = 50
    return {"main_images": image}


def test_a_missing_jaw_point_does_not_abort_the_mask():
    """A fixed jaw pixel can miss after a remount; the grasp must still run."""
    from types import SimpleNamespace

    points = []

    class HalfJaw(FakeSam3):
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            if point is not None:
                points.append(tuple(point))
                if tuple(point) == (430, 240):
                    return SimpleNamespace(
                        found=False, score=None, mask=None, reason=""
                    )
            return super().segment(
                frame, text_prompt=text_prompt, point=point, min_score=min_score
            )

    masker = sam3_mask.PolicyMasker(
        HalfJaw(found=("black pen",)), FrameEnv(), [(430, 240), (420, 400)]
    )
    masker.set_prompts(["black pen"], hide=["blue box"])
    observation = _observation_with(hidden_cols=(0, 21))

    image = masker(observation)["main_images"]  # must not raise

    assert image is not None
    assert masker._gripper is not None
    assert len(points) == 2  # the other point still contributed its mask

    masker(observation)
    assert len(points) == 2  # the jaw mask is captured once


def test_by_default_only_the_hide_items_are_painted_out():
    # ScoreAwareSam3: the pen is native columns 200-320, a neighbour 80-160.
    observation = _observation_with(hidden_cols=(0, 21), target_cols=(32, 64))
    masker = sam3_mask.PolicyMasker(
        ScoreAwareSam3(neighbour_score=0.9), FrameEnv(), [(430, 240)]
    )
    masker.set_prompts(["black pen"], hide=["blue box"])

    image = masker(observation)["main_images"]

    assert np.allclose(image[:, :18], 90, atol=4)  # the neighbour reads as table
    assert (image[:, 32:64] == 50).all()  # the target stays as it was
    assert np.allclose(image[:, 70:100], 90, atol=1)  # and so does the table
    assert (masker.masked, masker.unmasked) == (1, 0)


def test_a_hide_item_sam3_cannot_find_is_left_visible_and_reported(tmp_path):
    class NothingFound(FakeSam3):
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            from types import SimpleNamespace

            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[:, 500:520] = True
            if point is not None:
                return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")
            return SimpleNamespace(found=False, score=0.1, mask=None, reason="no")

    masker = sam3_mask.PolicyMasker(NothingFound(found=()), FrameEnv(), [(430, 240)])
    masker.dump_dir = tmp_path
    observation = _observation_with(hidden_cols=(0, 21))

    result = sam3_mask.set_policy_target("black pen", hide=["blue box"], masker=masker)

    assert result.data["hide_not_found"] == ["blue box"]
    assert result.data["keep_only"] is False
    assert (masker(observation)["main_images"][:, :20] == 200).all()
    assert len(result.images) == 1


def test_set_policy_target_attaches_a_preview_of_what_the_policy_gets(tmp_path):
    masker = sam3_mask.PolicyMasker(
        FakeSam3(found=("black pen",)), FrameEnv(), [(430, 240)]
    )
    masker.dump_dir = tmp_path

    result = sam3_mask.set_policy_target("black pen", masker=masker)

    assert result.images and result.images[0][:4] == b"\x89PNG"
    assert result.data["target"]["found"] is True


def test_without_hide_items_the_default_mode_leaves_the_image_alone():
    observation = _observation_with()
    masker = sam3_mask.PolicyMasker(
        FakeSam3(found=("black pen",)), FrameEnv(), [(430, 240)], prompts=["black pen"]
    )
    assert masker(observation) is observation


class ScoreAwareSam3:
    """Finds the neighbour only when asked to accept a low score, like SAM3 does."""

    def __init__(self, neighbour_score):
        self.neighbour_score = neighbour_score
        self.asked: dict[str, float] = {}

    def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
        from types import SimpleNamespace

        mask = np.zeros(frame.shape[:2], dtype=bool)
        if point is not None:
            mask[:, 500:520] = True
            return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")
        self.asked[text_prompt] = min_score
        if text_prompt == "black pen":
            mask[:, 200:320] = True
            return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")
        mask[:, 80:160] = True
        found = self.neighbour_score >= min_score
        return SimpleNamespace(
            found=found,
            score=self.neighbour_score,
            mask=mask if found else None,
            reason="low",
        )


def test_a_neighbour_seen_only_as_a_corner_is_still_hidden(tmp_path):
    sam3 = ScoreAwareSam3(neighbour_score=0.12)  # below SAM3's usual 0.2
    masker = sam3_mask.PolicyMasker(sam3, FrameEnv(), [(430, 240)])
    masker.dump_dir = tmp_path

    result = sam3_mask.set_policy_target("black pen", hide=["blue box"], masker=masker)

    assert sam3.asked["blue box"] == sam3_mask.HIDE_MIN_SCORE < 0.2
    assert sam3.asked["black pen"] == 0.2
    assert result.data["hide_not_found"] == []


def test_a_hide_phrase_that_looks_like_the_target_is_skipped_not_painted():
    """Two black markers: either pick is fine, so nothing is painted."""

    class SameObject(ScoreAwareSam3):
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            result = super().segment(
                frame, text_prompt=text_prompt, point=point, min_score=min_score
            )
            if text_prompt == "black marker on the left":
                result.mask = np.zeros(frame.shape[:2], dtype=bool)
                result.mask[:, 200:320] = True  # exactly the pen being held
                result.found = True
            return result

    observation = _observation_with(target_cols=(32, 64))
    masker = sam3_mask.PolicyMasker(SameObject(0.9), FrameEnv(), [(430, 240)])
    masker.set_prompts(["black pen"], hide=["black marker on the left"])
    masker.dump_dir = None
    report = masker.probe()
    assert report["__hide__"]["black marker on the left"]["skipped"] == (
        "looks like the target"
    )

    image = masker(observation)["main_images"]

    assert (image[:, 32:64] == 50).all()


def test_a_hide_phrase_that_matches_the_target_never_paints_over_it():
    """Two black markers: the phrase for the other one finds the held one."""

    class SameObject(ScoreAwareSam3):
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            result = super().segment(
                frame, text_prompt=text_prompt, point=point, min_score=min_score
            )
            if text_prompt == "black marker on the left":
                result.mask = np.zeros(frame.shape[:2], dtype=bool)
                result.mask[:, 200:320] = True  # exactly the pen being held
                result.found = True
            return result

    observation = _observation_with(target_cols=(32, 64))
    masker = sam3_mask.PolicyMasker(SameObject(0.9), FrameEnv(), [(430, 240)])
    result = sam3_mask.set_policy_target(
        "black pen", hide=["black marker on the left"], masker=masker
    )

    image = masker(observation)["main_images"]

    assert result.data["hide_skipped"] == {
        "black marker on the left": "looks like the target"
    }
    assert (image[:, 32:64] == 50).all()


def test_a_chunk_without_the_target_hides_its_neighbours_but_not_the_scene():
    """The held object is too close for SAM3; the other bin must still go."""

    class TargetLost(ScoreAwareSam3):
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            from types import SimpleNamespace

            if text_prompt == "black pen":
                return SimpleNamespace(found=False, score=0.1, mask=None, reason="no")
            return super().segment(
                frame, text_prompt=text_prompt, point=point, min_score=min_score
            )

    observation = _observation_with(hidden_cols=(0, 21))
    masker = sam3_mask.PolicyMasker(TargetLost(0.9), FrameEnv(), [(430, 240)])
    masker.set_prompts(["black pen"], hide=["blue box"])

    image = masker(observation)["main_images"]

    assert not (image[:, :18] == 200).any()  # the neighbour is painted over
    assert np.allclose(image[:, 40:80], 90, atol=2)  # the rest is untouched
    assert (masker.masked, masker.unmasked) == (1, 0)


def test_a_part_covering_most_of_the_target_is_ignored_and_reported(tmp_path):
    class WholeTool(ScoreAwareSam3):
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            result = super().segment(
                frame, text_prompt=text_prompt, point=point, min_score=min_score
            )
            if text_prompt == "metal shaft":  # matches the whole tool, not a sliver
                result.mask = np.zeros(frame.shape[:2], dtype=bool)
                result.mask[:, 200:320] = True
                result.found = True
            return result

    masker = sam3_mask.PolicyMasker(WholeTool(0.9), FrameEnv(), [(430, 240)])
    masker.dump_dir = tmp_path

    result = sam3_mask.set_policy_target(
        "black pen", hide_parts="metal shaft", masker=masker
    )
    observation = _observation_with(target_cols=(32, 64))

    assert result.data["parts"]["metal shaft"]["skipped"] == "covers most of the target"
    assert (masker(observation)["main_images"][:, 32:64] == 50).all()


def test_a_similar_item_is_reported_as_skipped(tmp_path):
    class SameObject(ScoreAwareSam3):
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            result = super().segment(
                frame, text_prompt=text_prompt, point=point, min_score=min_score
            )
            if text_prompt == "black marker":
                result.mask = np.zeros(frame.shape[:2], dtype=bool)
                result.mask[:, 200:320] = True
                result.found = True
            return result

    masker = sam3_mask.PolicyMasker(SameObject(0.9), FrameEnv(), [(430, 240)])
    masker.dump_dir = tmp_path

    result = sam3_mask.set_policy_target(
        "black pen", hide=["black marker", "blue box"], masker=masker
    )

    assert result.data["hide_skipped"] == {"black marker": "looks like the target"}
    assert "black marker" not in result.data["hide_found"]


def test_the_preview_png_has_red_and_blue_the_right_way_round(tmp_path):
    import io

    import imageio.v3 as iio

    masker = sam3_mask.PolicyMasker(
        FakeSam3(found=("black pen",)), FrameEnv(), [(430, 240)]
    )
    masker.dump_dir = tmp_path
    bgr = np.zeros((128, 128, 3), dtype=np.uint8)
    bgr[..., 2] = 255  # red, as the camera delivers it
    masker._publish(bgr)

    stored = iio.imread(tmp_path / "latest.png")
    assert tuple(stored[0, 0]) == (255, 0, 0)  # red in an RGB file

    png = sam3_mask._png(bgr, scale=1)
    assert tuple(iio.imread(io.BytesIO(png))[0, 0][:3]) == (255, 0, 0)


class BlueEverything(ScoreAwareSam3):
    """A phrase like "blue box" that also lands on the blue destination tub."""

    def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
        from types import SimpleNamespace

        if point is not None:
            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[:, 500:520] = True
            return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")
        mask = np.zeros(frame.shape[:2], dtype=bool)
        if text_prompt in ("blue box", "blue container"):
            mask[:, 300:420] = True  # the container, found by both phrases
        else:
            mask[:, 200:280] = True  # the marker being picked
        return SimpleNamespace(found=True, score=0.8, mask=mask, reason="")


def test_a_hide_phrase_never_paints_the_destination_container(tmp_path):
    masker = sam3_mask.PolicyMasker(BlueEverything(0.9), FrameEnv(), [(430, 240)])
    masker.dump_dir = tmp_path
    observation = {"main_images": np.full((128, 128, 3), 90, dtype=np.uint8)}
    observation["main_images"][:, 53:75] = 50  # the marker
    observation["main_images"][:, 80:112] = 40  # the destination container

    result = sam3_mask.set_policy_target(
        "black marker", container="blue container", hide=["blue box"], masker=masker
    )
    image = masker(observation)["main_images"]

    assert result.data["hide_skipped"] == {
        "blue box": "covers the destination container"
    }
    assert (image[:, 80:112] == 40).all()  # the destination survives
    assert (image[:, 53:75] == 50).all()


class TwoBins(ScoreAwareSam3):
    """Two bins that share a shape; only a point tells them apart."""

    def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
        from types import SimpleNamespace

        mask = np.zeros(frame.shape[:2], dtype=bool)
        if point is not None:
            row, col = point
            if row > 400:  # the gripper points, kept small and away from the bins
                mask[430:, 200:400] = True
                return SimpleNamespace(found=True, score=0.95, mask=mask, reason="")
            # a bin at each end of the table, with table in between
            if col < 320:
                mask[:, 40:160] = True  # the yellow bin
            else:
                mask[:, 480:640] = True  # the orange bin
            return SimpleNamespace(found=True, score=0.95, mask=mask, reason="")
        if text_prompt == "black pen":
            mask[:, 200:280] = True
            return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")
        mask[:, 320:] = True  # any "container" phrase finds the orange bin
        return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")


def test_the_two_bins_are_chosen_by_point_not_by_colour(tmp_path):
    masker = sam3_mask.PolicyMasker(TwoBins(0.9), FrameEnv(), [(430, 240)])
    masker.dump_dir = tmp_path
    observation = {"main_images": np.full((128, 128, 3), 90, dtype=np.uint8)}
    observation["main_images"][:, :21] = 20  # the yellow bin, native columns 40-160
    observation["main_images"][:, 32:53] = 50  # the pen, native columns 200-280
    observation["main_images"][:, 106:] = 40  # the orange bin, native columns 480-640

    result = sam3_mask.set_policy_target(
        "black pen",
        container="orange container",
        hide=["yellow container"],
        container_point=[100, 400],
        hide_points=[[100, 100]],
        masker=masker,
    )
    image = masker(observation)["main_images"]

    assert result.data["container_point"] == [100, 400]
    assert result.data["hide_points"] == [[100, 100]]
    assert (image[:, 106:] == 40).all()  # the destination survives
    assert (image[:, 32:53] == 50).all()  # the target survives
    # The other bin is gone, and the fill follows the table without a step.
    left = image[:, :18, 0].astype(int)
    assert ((left > 12) & (left < 32)).mean() < 0.02
    # Smooth across the filled area, up to the pen's real edge at column 32.
    assert np.abs(np.diff(image[64, :32, 0].astype(int))).max() < 25


def test_an_explicit_container_point_beats_the_remembered_container(tmp_path):
    """A fresh pixel is exact for this pose; the remembered point may not be."""

    class RecordingSam3(TwoBins):
        def __init__(self):
            super().__init__(0.9)
            self.points = []

        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            self.points.append(point)
            return super().segment(
                frame, text_prompt=text_prompt, point=point, min_score=min_score
            )

    sam3 = RecordingSam3()
    masker = sam3_mask.PolicyMasker(sam3, FrameEnv(), [(430, 240)])
    masker.dump_dir = tmp_path
    # Measured at an earlier pose, so re-projecting it here lands on the table.
    masker._named_world["blue"] = np.array([0.4, 0.0, -0.03])

    sam3_mask.set_policy_target(
        "black pen",
        container="blue",
        container_point=[73, 360],
        masker=masker,
    )

    assert [73, 360] in [list(point) for point in sam3.points if point is not None]


def test_a_point_outside_the_native_image_is_refused_with_its_range(tmp_path):
    masker = sam3_mask.PolicyMasker(
        FakeSam3(found=("black pen",)), FrameEnv(), [(430, 240)]
    )
    masker.dump_dir = tmp_path

    with pytest.raises(ValueError, match="outside the native wrist image 640x480"):
        sam3_mask.set_policy_target(
            "black pen", container_point=[20, 760], masker=masker
        )
    assert not masker.ready


def test_a_negative_point_means_no_point_rather_than_an_error(tmp_path):
    masker = sam3_mask.PolicyMasker(
        FakeSam3(found=("black pen",)), FrameEnv(), [(430, 240)]
    )
    masker.dump_dir = tmp_path

    result = sam3_mask.set_policy_target(
        "black pen",
        container_point=[-1, -1],
        hide_points=[[-1, -1]],
        masker=masker,
    )

    assert result.data["container_point"] is None
    assert result.data["hide_points"] == []


class WallFinder(ScoreAwareSam3):
    """A point on the table: SAM3 returns the whole surface, not an object."""

    def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
        from types import SimpleNamespace

        mask = np.zeros(frame.shape[:2], dtype=bool)
        if point is not None and point[0] > 400:
            mask[420:440, 200:400] = True  # the gripper points
            return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")
        if text_prompt == "black pen":
            mask[:, 200:280] = True
            return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")
        mask[:, :] = True  # everything
        return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")


def test_a_hide_mask_covering_the_whole_view_is_not_painted():
    observation = {"main_images": np.full((128, 128, 3), 90, dtype=np.uint8)}
    masker = sam3_mask.PolicyMasker(WallFinder(0.9), FrameEnv(), [(430, 240)])
    masker.set_prompts(["black pen"], hide=["table"])

    assert masker(observation) is observation
    assert (masker.masked, masker.unmasked) == (0, 1)


class WorldCalibration:
    """A calibration whose projection shrinks to nothing as the arm turns."""

    def __init__(self, visible_until_row=400):
        self.visible_until_row = visible_until_row
        self.pose = 0
        self.image_size = (640, 480)

    def table_point(self, pixel, joints, kinematics):
        return {"point": np.array([0.25, 0.0, -0.02])}

    def project(self, point, joints, kinematics):
        if self.pose == 0:
            return (200.0, 100.0)
        return None  # the bin is out of this frame


class MovingEnv(FrameEnv):
    def __init__(self, calibration):
        self.calibration = calibration

    def get_robot_state(self):
        return {"joint_position": [0.0] * 5, "gripper_position": 0.0}


def test_a_bin_out_of_frame_is_not_painted_at_its_old_pixel(tmp_path):
    calibration = WorldCalibration()
    masker = sam3_mask.PolicyMasker(
        FakeSam3(found=("black pen",)),
        MovingEnv(calibration),
        [(430, 240)],
        calibration=calibration,
    )
    masker.dump_dir = tmp_path
    masker.set_prompts(["black pen"], hide=["x"], hide_points=[[200, 100]])
    assert masker._hide_world, "the pixel became a world point"

    calibration.pose = 1  # the arm turned and the bin left the frame

    assert masker._hide_point_list() == []


def test_an_explicit_container_point_is_reprojected_like_a_hide_point():
    class ChangingCalibration(WorldCalibration):
        def project(self, point, joints, kinematics):
            return (200.0, 100.0) if self.pose == 0 else (220.0, 120.0)

    calibration = ChangingCalibration()
    masker = sam3_mask.PolicyMasker(
        FakeSam3(found=("black pen", "box")),
        MovingEnv(calibration),
        [(430, 240)],
        calibration=calibration,
    )
    masker.set_prompts(["black pen", "box"], container_point=[100, 200], hide_points=[])

    assert masker._container_world is not None
    assert masker._container_pixel_now() == (100, 200)
    calibration.pose = 1
    assert masker._container_pixel_now() == (120, 220)


def test_a_hide_point_that_cannot_be_converted_stays_a_pixel():
    class PartialCalibration(WorldCalibration):
        def table_point(self, pixel, joints, kinematics):
            if tuple(int(v) for v in pixel) == (80, 70):
                raise ValueError("flat ray")
            return super().table_point(pixel, joints, kinematics)

    calibration = PartialCalibration()
    masker = sam3_mask.PolicyMasker(
        FakeSam3(found=("black pen",)),
        MovingEnv(calibration),
        [(430, 240)],
        calibration=calibration,
    )
    masker.set_prompts(["black pen"], hide_points=[[50, 60], [70, 80]])

    assert masker._hide_point_list() == [(100, 200), (70, 80)]


def test_a_copied_table_patch_never_brings_invalid_pixels_into_the_hole():
    image = np.full((128, 128, 3), 90, dtype=np.uint8)
    image[:, 60:64] = 250  # a target stripe in the offset source patch
    hidden = np.zeros((128, 128), dtype=bool)
    hidden[:, 20:40] = True
    invalid = np.zeros((128, 128), dtype=bool)
    invalid[:, 60:64] = True

    out = sam3_mask.paint_hidden(image, hidden, exclude=invalid)

    assert not (out[:, 20:40] == 250).any()


def test_a_slanted_bin_is_contacted_at_its_middle_column():
    """The contact pixel is the bin's middle column, not its lowest corner."""

    class SlantedBin:
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            from types import SimpleNamespace

            mask = np.zeros(frame.shape[:2], dtype=bool)
            # A bin seen from its right: the near edge runs up to the right, so
            # its lowest pixel is the left corner, at column 20.
            for row in range(120, 383):
                left = int(20 + (row - 120) * 0.0)
                right = int(230 - (row - 120) * 0.55)
                if right > left:
                    mask[row, left:right] = True
            return SimpleNamespace(found=True, score=0.95, mask=mask, reason="")

    masker = sam3_mask.PolicyMasker(SlantedBin(), FrameEnv(), [(430, 240)])

    row, column = masker._contact_pixel((225, 110), (480, 640))

    # Middle of the bin's columns, not the lowest pixel's corner.
    assert 80 <= column <= 160, column
    assert row > 300


def test_a_container_that_measures_outside_the_arm_reach_is_refused():
    class FarBin(ScoreAwareSam3):
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            from types import SimpleNamespace

            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[300:380, 250:350] = True
            return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")

    class FarCalibration:
        def table_point(self, pixel, joints, kinematics):
            return {"point": np.array([0.64, 0.1, -0.03])}

    masker = sam3_mask.PolicyMasker(
        FarBin(0.9), FrameEnv(), [(430, 240)], calibration=FarCalibration()
    )

    with pytest.raises(ValueError, match="beyond the 0.62 m"):
        masker.remember("orange", (100, 100), np.zeros(5), (480, 640))

    assert masker._named_world == {}


def test_a_container_near_the_reach_limit_is_kept_with_a_warning():
    """0.55 m is where a rim pixel lands; it is still worth trying."""

    class NearLimitBin(ScoreAwareSam3):
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            from types import SimpleNamespace

            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[300:380, 250:350] = True
            return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")

    class NearLimitCalibration:
        def table_point(self, pixel, joints, kinematics):
            return {"point": np.array([0.55, 0.1, -0.03])}

        def base_from_camera(self, joints, kinematics):
            # The arm stands at the origin, so away from the camera is outward.
            return np.eye(4)

    masker = sam3_mask.PolicyMasker(
        NearLimitBin(0.9), FrameEnv(), [(430, 240)], calibration=NearLimitCalibration()
    )

    data = masker.remember("yellow", (100, 100), np.zeros(5), (480, 640))

    assert "warning" in data
    assert data["contact_range_m"] == pytest.approx(0.55, abs=0.01)
    # Half the bin's depth further from the arm: the middle of the floor.
    assert data["range_m"] == pytest.approx(0.62, abs=0.01)
    assert data["table_point_m"][0] > data["contact_point_m"][0]
    assert "yellow" in masker._named_world


def test_neighbours_are_still_hidden_when_the_target_cannot_be_segmented():
    """A held object is too close for SAM3; the other bin must still go."""
    from types import SimpleNamespace

    class TargetLost:
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            if text_prompt == "red screwdriver":
                return SimpleNamespace(
                    found=False, score=0.05, mask=None, reason="close"
                )
            mask = np.zeros(frame.shape[:2], dtype=bool)
            if point is not None and point[0] > 400:  # the gripper points
                mask[430:, 200:400] = True
            else:  # the hide point: the bin on the right of the image
                mask[:, 400:] = True
            return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")

    class Env:
        def get_raw_frames(self):
            return {"wrist_1": np.zeros((480, 640, 3), dtype=np.uint8)}

    observation = {"main_images": np.full((128, 128, 3), 90, dtype=np.uint8)}
    observation["main_images"][:, 106:] = 40  # the other bin, right side
    masker = sam3_mask.PolicyMasker(TargetLost(), Env(), [(430, 240)])
    masker.set_prompts(["red screwdriver"], hide=["x"])
    masker._hide_points = [(120, 560)]

    image = masker(observation)["main_images"]

    assert not (image[:, 106:] == 40).any()  # the bin is painted over


def test_a_hole_at_the_image_edge_does_not_index_past_the_frame():
    """The fill once crashed the whole grasp: index 146 of a 128-wide image."""
    image = np.full((128, 128, 3), 90, dtype=np.uint8)
    image[:, 96:] = 20  # a bin against the right edge
    hole = np.zeros((128, 128), dtype=bool)
    hole[:, 96:] = True

    out = sam3_mask.paint_hidden(image, hole)

    assert out.shape == image.shape
    assert not (out[:, 96:] == 20).any()  # the bin is gone


def test_the_masker_masks_when_only_the_target_is_in_view():
    observation = {"main_images": np.full((128, 128, 3), 7, dtype=np.uint8)}
    observation["main_images"][:, 100:] = 200  # a neighbour away from the target
    masker = sam3_mask.PolicyMasker(
        FakeSam3(found=("small blue box",)),
        FrameEnv(),
        [(430, 240)],
        prompts=["small blue box", "large orange box"],
        keep_only=True,
    )

    out = masker(observation)

    assert out is not observation
    assert (masker.masked, masker.unmasked) == (1, 0)
    assert masker.found_counts == {"small blue box": 1, "large orange box": 0}


class _StubCalibration:
    """Enough of the wrist calibration for recall; the masks are refused first."""

    def table_point(self, pixel, joints, kinematics):
        return {"point": np.array([0.35, 0.05, -0.031])}

    def base_from_camera(self, joints, kinematics):
        return np.eye(4)


def _masker(sam3):
    return sam3_mask.PolicyMasker(
        sam3, FrameEnv(), [(430, 240)], calibration=_StubCalibration()
    )


def test_a_pixel_on_the_table_is_refused_not_turned_into_a_container():
    """The table segments as one region across the frame; its bottom edge is meaningless."""
    from types import SimpleNamespace

    class Table:
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[80:480, :] = True  # spans the full width, touches the bottom
            return SimpleNamespace(found=True, score=0.74, mask=mask, reason="")

    with pytest.raises(ValueError, match="spans the whole"):
        _masker(Table()).remember("pink", (190, 410), np.zeros(5), (480, 640))


def test_a_speck_of_a_mask_is_refused_not_measured():
    """A prompt just outside the container returns a few pixels, not a container."""
    from types import SimpleNamespace

    class Speck:
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[267:275, 580:588] = True
            return SimpleNamespace(found=True, score=0.87, mask=mask, reason="")

    with pytest.raises(ValueError, match="did not land on a container"):
        _masker(Speck()).remember("pink", (267, 584), np.zeros(5), (480, 640))


def test_a_pixel_that_marks_the_middle_is_not_stepped_inwards():
    """A spot drawn on the container needs no near-edge guesswork."""
    from types import SimpleNamespace

    seen = []

    class Whole:
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            seen.append(point)
            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[200:380, 240:520] = True
            return SimpleNamespace(found=True, score=0.95, mask=mask, reason="")

    class Calibration:
        def table_point(self, pixel, joints, kinematics):
            return {"point": np.array([0.30, -0.10, -0.031])}

        def base_from_camera(self, joints, kinematics):
            return np.eye(4)

    masker = sam3_mask.PolicyMasker(
        Whole(), FrameEnv(), [(430, 240)], calibration=Calibration()
    )

    data = masker.remember("pink", (300, 380), np.zeros(5), (480, 640), at_centre=True)

    assert data["table_point_m"] == pytest.approx([0.30, -0.10, -0.031], abs=1e-6)
    assert data["contact_point_m"] == pytest.approx([0.30, -0.10, -0.031], abs=1e-6)
    # The near edge is one radius toward the arm, so a far plate still has a
    # reachable stage.
    range_m = float(np.hypot(0.30, -0.10))
    assert data["near_edge_range_m"] == pytest.approx(range_m - 0.07, abs=1e-3)
    assert data["stage"]["reach_m"] == data["near_edge_range_m"]


def test_remember_container_refuses_a_stale_step(tmp_path):
    """The mask comes from the live frame; an older step mixes two poses."""
    from rpent.session import EnvState

    state = EnvState(tmp_path / "state")
    for pan in (0.0, 0.3):
        with state.record_step(state={"joint_position": [pan, 0.0, 0.0, 0.0, 0.0]}):
            state.save("wrist_raw.png", np.zeros((480, 640, 3), np.uint8))
    masker = sam3_mask.PolicyMasker(FakeSam3(found=("blue",)), FrameEnv(), [(430, 240)])

    with pytest.raises(ValueError, match="different arm pose"):
        sam3_mask.remember_container("blue", 10, 10, step=0, masker=masker, state=state)


def test_a_centre_mark_may_segment_as_only_a_few_pixels():
    """The dot on a plate is what the planner clicks; its own mask is tiny."""
    from types import SimpleNamespace

    class Mark:
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[100:108, 398:406] = True  # the dot, 8x8 pixels
            return SimpleNamespace(found=True, score=0.9, mask=mask, reason="")

    class Calibration:
        def table_point(self, pixel, joints, kinematics):
            return {"point": np.array([0.31, 0.12, -0.031])}

        def base_from_camera(self, joints, kinematics):
            return np.eye(4)

    masker = sam3_mask.PolicyMasker(
        Mark(), FrameEnv(), [(430, 240)], calibration=Calibration()
    )

    data = masker.remember("blue", (104, 402), np.zeros(5), (480, 640), at_centre=True)

    assert data["table_point_m"] == pytest.approx([0.31, 0.12, -0.031], abs=1e-6)


def test_a_centre_mark_may_sit_on_a_plate_that_runs_past_the_bottom_edge():
    """A far plate never fits the frame; its centre mark is still the measurement."""
    from types import SimpleNamespace

    class Clipped:
        def segment(self, frame, *, text_prompt=None, point=None, min_score=0.2):
            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[300:480, 250:430] = True  # the plate continues below the frame
            return SimpleNamespace(found=True, score=0.93, mask=mask, reason="")

    class Calibration:
        def table_point(self, pixel, joints, kinematics):
            return {"point": np.array([0.45, 0.10, -0.031])}

        def base_from_camera(self, joints, kinematics):
            return np.eye(4)

    masker = sam3_mask.PolicyMasker(
        Clipped(), FrameEnv(), [(430, 240)], calibration=Calibration()
    )

    data = masker.remember("pink", (350, 340), np.zeros(5), (480, 640), at_centre=True)

    assert data["table_point_m"] == pytest.approx([0.45, 0.10, -0.031], abs=1e-6)
