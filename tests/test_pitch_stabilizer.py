from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from app.detection import pitch_stabilizer as ps
from app.detection.detection_loader import load_reference_detections
from app.detection.pitch_homography import KEYPOINT_PITCH_POINTS
from app.detection.pitch_stabilizer import PitchStabilizer
from tests.detection_fixtures import detection_entry, reference_frame, write_detection_file

BASE_P2I = np.array(
    [
        [4.0, 0.0, 20.0],
        [0.0, 4.0, 30.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
LABELS = list(KEYPOINT_PITCH_POINTS)
MIDLINE_LABELS = [
    label
    for label, (x, _y) in KEYPOINT_PITCH_POINTS.items()
    if abs(x - 52.5) < 0.1 or label.startswith("CENTER_CIRCLE")
]
SPARSE_LABELS = LABELS[:5]
PROBE_PITCH = [(x, y) for x in (15.0, 52.5, 90.0) for y in (12.0, 34.0, 56.0)]


def pitch_to_image(
    *,
    tx: float = 0.0,
    ty: float = 0.0,
    zoom: float = 1.0,
    rotation: float = 0.0,
) -> np.ndarray:
    cx, cy = 230.0, 166.0
    c, s = math.cos(rotation), math.sin(rotation)
    similarity = np.array(
        [
            [zoom * c, -zoom * s, tx + cx - zoom * (c * cx - s * cy)],
            [zoom * s, zoom * c, ty + cy - zoom * (s * cx + c * cy)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return similarity @ BASE_P2I


def keypoints_for(p2i: np.ndarray) -> dict[str, list[float]]:
    keypoints: dict[str, list[float]] = {}
    for label, (x, y) in KEYPOINT_PITCH_POINTS.items():
        vector = p2i @ np.array([x, y, 1.0])
        keypoints[label] = [float(vector[0] / vector[2]), float(vector[1] / vector[2])]
    return keypoints


def subset_keypoints(
    keypoints: dict[str, list[float]], labels: list[str]
) -> dict[str, list[float]]:
    return {label: keypoints[label] for label in labels}


def rotated_label_keypoints(
    keypoints: dict[str, list[float]], shift: int = 7
) -> dict[str, list[float]]:
    values = [keypoints[label] for label in LABELS]
    return {LABELS[index]: values[(index + shift) % len(LABELS)] for index in range(len(LABELS))}


def probe_pixels(p2i: np.ndarray) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for x, y in PROBE_PITCH:
        vector = p2i @ np.array([x, y, 1.0])
        result.append((float(vector[0] / vector[2]), float(vector[1] / vector[2])))
    return result


def player_pairs_for(p2i: np.ndarray) -> list[tuple[float, float, float, float]]:
    return [(u, v, x, y) for (x, y), (u, v) in zip(PROBE_PITCH, probe_pixels(p2i), strict=True)]


def coordinate_error_m(homography: object | None, p2i: np.ndarray) -> tuple[float, float]:
    assert homography is not None
    errors: list[float] = []
    for (x, y), (u, v) in zip(PROBE_PITCH, probe_pixels(p2i), strict=True):
        world = homography.image_to_pitch_point(u, v)
        assert world is not None
        errors.append(math.hypot(world[0] - x, world[1] - y))
    return (max(errors), float(np.median(errors)))


def update_frame(
    stabilizer: PitchStabilizer,
    index: int,
    p2i: np.ndarray,
    *,
    keypoints: object = ...,
    probes: list[tuple[float, float]] | None = None,
    player_pairs: list[tuple[float, float, float, float]] | None = None,
) -> object | None:
    kp = keypoints_for(p2i) if keypoints is ... else keypoints
    return stabilizer.update(
        index,
        keypoints=kp,
        probes=probe_pixels(p2i) if probes is None else probes,
        player_pairs=player_pairs,
    )


def seeded_stabilizer(p2i: np.ndarray, fps: float = 30.0) -> PitchStabilizer:
    stabilizer = PitchStabilizer(fps)
    obj = update_frame(stabilizer, 0, p2i)
    assert obj is not None
    assert stabilizer.last_source == "seed"
    return stabilizer


def test_seed_and_slow_camera_motion_follow_true_view() -> None:
    views = [
        pitch_to_image(),
        pitch_to_image(tx=5.0),
        pitch_to_image(tx=10.0, zoom=1.01),
        pitch_to_image(tx=15.0, zoom=1.02, rotation=0.004),
        pitch_to_image(tx=20.0, zoom=1.02, rotation=0.008),
    ]
    stabilizer = PitchStabilizer(30.0)
    for index, p2i in enumerate(views):
        obj = update_frame(stabilizer, index, p2i)
        assert obj is not None
        maximum, _median = coordinate_error_m(obj, p2i)
        assert maximum <= 0.5
        if index == 0:
            assert stabilizer.last_source == "seed"
        else:
            assert stabilizer.last_source in {"obs", "temporal"}
    assert stabilizer.H is not None
    shifted_error = coordinate_error_m(
        ps._make_pitch_homography(stabilizer.H, stabilizer.pairs or [], 1),
        views[-1],
    )
    assert shifted_error[0] <= 0.5


def test_shuffled_keypoint_labels_follow_motion_via_temporal_memory() -> None:
    views = [pitch_to_image(tx=5.0 * index) for index in range(4)]
    stabilizer = seeded_stabilizer(views[0])
    for index in range(1, 4):
        kp = rotated_label_keypoints(keypoints_for(views[index]))
        obj = update_frame(stabilizer, index, views[index], keypoints=kp)
        assert obj is not None
        assert stabilizer.last_source == "temporal"
        maximum, _median = coordinate_error_m(obj, views[index])
        assert maximum <= 0.75


def test_sparse_midline_keypoints_never_seed_and_do_not_corrupt_tracking() -> None:
    cold = PitchStabilizer(30.0)
    for index in range(3):
        view = pitch_to_image(tx=4.0 * index)
        kp = subset_keypoints(keypoints_for(view), MIDLINE_LABELS)
        assert update_frame(cold, index, view, keypoints=kp) is None
        assert cold.last_source == "no_state"
    assert cold.backfilled() == {}

    views = [pitch_to_image(tx=5.0 * index) for index in range(4)]
    stabilizer = seeded_stabilizer(views[0])
    for index in range(1, 4):
        kp = subset_keypoints(keypoints_for(views[index]), MIDLINE_LABELS)
        obj = update_frame(stabilizer, index, views[index], keypoints=kp)
        assert obj is not None
        assert stabilizer.last_source not in {"seed", "obs"}
        maximum, _median = coordinate_error_m(obj, views[index])
        assert maximum <= 0.75


def test_geometry_checks_reject_mirrored_collapsed_and_horizon_crossing_fits() -> None:
    view = pitch_to_image()
    kp = keypoints_for(view)
    fitted = ps.ph.pitch_homography_from_keypoints(kp)
    assert fitted is not None
    pairs = ps.ph._keypoint_correspondences(kp)
    H = np.array(fitted.image_to_pitch, dtype=np.float64)
    uv = np.array([[p[0], p[1]] for p in pairs], dtype=np.float64)
    probes = probe_pixels(view)
    assert ps._valid_geometry(H, uv, probes)

    mirrored = np.array([[-0.25, 0.0, 5.0], [0.0, 0.25, -7.5], [0.0, 0.0, 1.0]])
    assert not ps._valid_geometry(mirrored, uv, probes)
    assert not ps._check_geometry(mirrored, pairs)

    collapsed = np.array([[0.25, 0.0, -5.0], [0.0, 0.0025, 0.0], [0.0, 0.0, 1.0]])
    assert not ps._valid_geometry(collapsed, uv, probes)

    horizon_mixed = H.copy()
    horizon_mixed[2, 0] = -0.01
    assert not ps._valid_geometry(horizon_mixed, uv, probes)

    strict_midline_labels = [
        label for label, (x, _y) in KEYPOINT_PITCH_POINTS.items() if abs(x - 52.5) < 0.1
    ]
    midline = subset_keypoints(kp, strict_midline_labels)
    stabilizer = PitchStabilizer(30.0)
    raw_uv = ps._raw_keypoint_uv(midline)
    assert stabilizer._keypoint_observation(midline, probes, raw_uv) is None

    circle = subset_keypoints(kp, MIDLINE_LABELS)
    circle_obs = stabilizer._keypoint_observation(circle, probes, ps._raw_keypoint_uv(circle))
    assert circle_obs is None or circle_obs.p90 > ps.OBS_P90_MAX_M


def test_dramatic_zoom_rotation_and_translation_are_rejected_as_cuts() -> None:
    base = pitch_to_image()
    for change in (
        {"zoom": 1.4},
        {"rotation": 0.3},
        {"tx": 250.0},
    ):
        stabilizer = seeded_stabilizer(base)
        other = pitch_to_image(**change)
        assert update_frame(stabilizer, 1, other) is None
        assert stabilizer.last_source in {"cut_obs", "pred_contain"}
        assert stabilizer.H is None
        recovered = None
        for index in (2, 3, 4):
            recovered = update_frame(stabilizer, index, base)
            if recovered is not None:
                break
            assert stabilizer.last_source in {"cooldown", "no_state"}
        assert recovered is not None
        assert stabilizer.last_source == "seed"
        assert coordinate_error_m(recovered, base)[0] <= 0.25

    stabilizer = seeded_stabilizer(base)
    other = pitch_to_image(zoom=1.4)
    for index in range(1, 7):
        assert update_frame(stabilizer, index, other) is None
        assert stabilizer.last_source in {
            "cut_obs",
            "pred_contain",
            "cooldown",
            "cut_reject",
        }
    recovered = update_frame(stabilizer, 7, base)
    assert recovered is not None
    assert stabilizer.last_source == "seed"


def test_slow_zoom_is_accepted_step_by_step() -> None:
    stabilizer = PitchStabilizer(30.0)
    for index in range(8):
        view = pitch_to_image(zoom=1.0 + 0.01 * index)
        obj = update_frame(stabilizer, index, view)
        assert obj is not None
        assert coordinate_error_m(obj, view)[0] <= 0.25


def test_motion_estimator_rate_limits_reject_dramatic_changes() -> None:
    base_uv = ps._raw_keypoint_uv(keypoints_for(BASE_P2I))
    assert ps._estimate_motion(base_uv, base_uv, 1) is not None
    for change in ({"zoom": 1.4}, {"rotation": 0.3}, {"tx": 220.0}):
        other_uv = ps._raw_keypoint_uv(keypoints_for(pitch_to_image(**change)))
        assert ps._estimate_motion(base_uv, other_uv, 1) is None


def test_closeup_non_main_frames_hide_and_main_camera_reseeds() -> None:
    view = pitch_to_image()
    stabilizer = seeded_stabilizer(view)
    closeup_probes = probe_pixels(view)[:3]
    for index in (1, 2):
        assert update_frame(stabilizer, index, view, probes=closeup_probes) is None
        assert stabilizer.last_source == "non_main"
    recovered = update_frame(stabilizer, 3, view)
    assert recovered is not None
    assert stabilizer.last_source == "seed"

    cold = PitchStabilizer(30.0)
    assert update_frame(cold, 0, view, probes=closeup_probes) is None
    assert cold.last_source == "non_main"


def test_player_secondary_channel_is_conservative_and_cannot_seed_or_poison() -> None:
    base = pitch_to_image()
    one_pixel = pitch_to_image(tx=1.0)
    stabilizer = seeded_stabilizer(base)
    obj = update_frame(
        stabilizer,
        1,
        one_pixel,
        keypoints={},
        player_pairs=player_pairs_for(one_pixel),
    )
    assert obj is not None
    assert stabilizer.last_source == "player"
    assert coordinate_error_m(obj, one_pixel)[0] <= 0.25

    poison = [
        (u, v, x, y + 12.0)
        for (x, y), (u, v) in zip(PROBE_PITCH, probe_pixels(one_pixel), strict=True)
    ]
    poisoned = seeded_stabilizer(base)
    obj = update_frame(
        poisoned,
        1,
        one_pixel,
        keypoints={},
        player_pairs=poison,
    )
    assert obj is not None
    assert poisoned.last_source != "player"
    assert coordinate_error_m(obj, one_pixel)[0] <= 0.5

    three_pixels = pitch_to_image(tx=3.0)
    far = seeded_stabilizer(base)
    obj = update_frame(
        far,
        1,
        three_pixels,
        keypoints={},
        player_pairs=player_pairs_for(three_pixels),
    )
    assert obj is not None
    assert far.last_source != "player"
    assert coordinate_error_m(obj, three_pixels)[0] <= 1.0

    cold = PitchStabilizer(30.0)
    assert (
        cold.update(
            0,
            keypoints={},
            probes=probe_pixels(base),
            player_pairs=player_pairs_for(base),
        )
        is None
    )
    assert cold.last_source == "no_state"


def test_leading_frames_backfilled_after_first_trusted_seed() -> None:
    views = [pitch_to_image(tx=4.0 * index) for index in range(9)]
    stabilizer = PitchStabilizer(30.0)
    for index in range(5):
        kp = subset_keypoints(keypoints_for(views[index]), SPARSE_LABELS)
        assert update_frame(stabilizer, index, views[index], keypoints=kp) is None
        assert stabilizer.last_source == "no_state"
    seeded = update_frame(stabilizer, 5, views[5])
    assert seeded is not None
    assert stabilizer.last_source == "seed"
    backfilled = stabilizer.backfilled()
    assert sorted(backfilled) == [0, 1, 2, 3, 4]
    for index, homography in backfilled.items():
        assert coordinate_error_m(homography, views[index])[0] <= 0.5
    for index in range(6, 9):
        obj = update_frame(stabilizer, index, views[index])
        assert obj is not None
        assert coordinate_error_m(obj, views[index])[0] <= 0.5


def test_memory_is_bounded_and_hides_when_keypoints_disappear() -> None:
    view = pitch_to_image()
    stabilizer = seeded_stabilizer(view)
    for index in range(1, ps.MAX_UNANCHORED_STEPS + 1):
        obj = update_frame(stabilizer, index, view, keypoints={})
        assert obj is not None
    dropped = update_frame(stabilizer, ps.MAX_UNANCHORED_STEPS + 1, view, keypoints={})
    assert dropped is None
    assert stabilizer.last_source not in {"hold", "pred", "temporal"}

    fast = PitchStabilizer(5.0)
    assert update_frame(fast, 0, view) is not None
    assert update_frame(fast, 2, view, keypoints={}) is None


def test_stabilizer_is_deterministic_and_bounded_in_runtime() -> None:
    frames = []
    for index in range(60):
        view = pitch_to_image(tx=2.0 * index, zoom=1.0 + 0.0005 * index)
        mode = index % 5
        if mode in (0, 1):
            kp: object = keypoints_for(view)
        elif mode == 2:
            kp = rotated_label_keypoints(keypoints_for(view))
        elif mode == 3:
            kp = subset_keypoints(keypoints_for(view), MIDLINE_LABELS)
        else:
            kp = {}
        frames.append((index, view, kp))

    def run() -> tuple[list[list[list[float]] | None], list[str]]:
        stabilizer = PitchStabilizer(30.0)
        matrices: list[list[list[float]] | None] = []
        sources: list[str] = []
        for index, view, kp in frames:
            obj = update_frame(stabilizer, index, view, keypoints=kp)
            matrices.append(None if obj is None else obj.image_to_pitch.tolist())
            sources.append(stabilizer.last_source)
        return matrices, sources

    start = time.perf_counter()
    first_matrices, first_sources = run()
    elapsed = time.perf_counter() - start
    second_matrices, second_sources = run()
    assert first_sources == second_sources
    for left, right in zip(first_matrices, second_matrices, strict=True):
        if left is None:
            assert right is None
        else:
            assert right is not None
            assert np.asarray(left) == pytest.approx(np.asarray(right), abs=1e-12)
    assert elapsed < 10.0


def _near_touchline_y(pitch_to_image: np.ndarray, image_x: float) -> float:
    start = ps._project_points(pitch_to_image, np.array([[0.0, 68.0]]))[0]
    end = ps._project_points(pitch_to_image, np.array([[105.0, 68.0]]))[0]
    slope = (end[1] - start[1]) / (end[0] - start[0])
    return float(start[1] + slope * (image_x - start[0]))


def test_temporal_smoothing_stabilizes_extrapolated_near_touchline() -> None:
    perspective = np.array(
        [
            [3.2, 0.7, 40.0],
            [-0.2, 2.5, 80.0],
            [0.004, 0.006, 1.0],
        ],
        dtype=np.float64,
    )
    near_labels = [label for label, (_x, y) in KEYPOINT_PITCH_POINTS.items() if y >= 45.0]
    image_x = 150.0
    truth = _near_touchline_y(perspective, image_x)
    stabilizer = PitchStabilizer(30.0)
    probes = probe_pixels(perspective)
    assert update_frame(stabilizer, 0, perspective, probes=probes) is not None
    raw_values: list[float] = []
    output_values: list[float] = []
    for index in range(1, 7):
        keypoints = keypoints_for(perspective)
        delta = 8.0 if index % 2 else -8.0
        for label in near_labels:
            keypoints[label] = [keypoints[label][0], keypoints[label][1] + delta]
        raw_obs = stabilizer._keypoint_observation(
            keypoints,
            probes,
            ps._raw_keypoint_uv(keypoints),
        )
        assert raw_obs is not None
        obj = update_frame(
            stabilizer,
            index,
            perspective,
            keypoints=keypoints,
            probes=probes,
        )
        assert obj is not None
        assert stabilizer.last_source == "obs"
        raw_values.append(_near_touchline_y(np.linalg.inv(raw_obs.H), image_x))
        output_values.append(_near_touchline_y(obj.pitch_to_image, image_x))

    raw_span = max(raw_values) - min(raw_values)
    output_span = max(output_values) - min(output_values)
    assert raw_span > 4.0
    assert output_span < 0.4 * raw_span
    assert max(abs(value - truth) for value in output_values) <= 2.5


def test_player_pairs_never_override_trusted_keypoint_observation() -> None:
    base = pitch_to_image()
    moved = pitch_to_image(tx=1.0)
    shifted = [
        (u, v, x + 3.0, y) for (x, y), (u, v) in zip(PROBE_PITCH, probe_pixels(moved), strict=True)
    ]
    plain = seeded_stabilizer(base)
    plain_obj = update_frame(plain, 1, moved)
    asserted = seeded_stabilizer(base)
    asserted_obj = update_frame(asserted, 1, moved, player_pairs=shifted)
    assert plain_obj is not None and asserted_obj is not None
    assert asserted.last_source == "obs"
    assert asserted_obj.image_to_pitch == pytest.approx(plain_obj.image_to_pitch, abs=1e-9)
    assert coordinate_error_m(asserted_obj, moved)[0] <= 0.25


def _player_entry(u: float, v: float, raw_pitch: tuple[float, float]) -> dict[str, object]:
    return detection_entry(
        u - 10.0,
        v - 40.0,
        u + 10.0,
        v,
        confidence=0.9,
        pitch=raw_pitch,
    )


def test_loader_projects_stabilized_player_coordinates_and_preserves_raw_fallback(
    tmp_path: Path,
) -> None:
    view = pitch_to_image()
    players: dict[str, object] = {}
    for player_id, (u, v) in enumerate(probe_pixels(view), start=1):
        players[str(player_id)] = _player_entry(u, v, (1.0, 1.0))
    outside_x, outside_y = 110.0, 34.0
    outside_pixel = view @ np.array([outside_x, outside_y, 1.0])
    outside_u, outside_v = float(outside_pixel[0]), float(outside_pixel[1])
    players["99"] = _player_entry(outside_u, outside_v, (10.0, 10.0))

    frames = {
        0: reference_frame(
            {"Player": players},
            keypoints=keypoints_for(view),
        ),
        50: reference_frame(
            {
                "Player": {
                    str(index): _player_entry(
                        100.0 + 20.0 * index,
                        200.0,
                        (20.0, 10.0),
                    )
                    for index in range(1, 7)
                }
            },
            keypoints={},
        ),
    }
    json_path, _ = write_detection_file(tmp_path, frames)
    dataset = load_reference_detections(json_path)
    assert dataset.warnings == ()
    stabilized = dataset.frames[0]
    assert stabilized.homography is not None
    for index, ((x, y), _pixel) in enumerate(
        zip(PROBE_PITCH, probe_pixels(view), strict=True), start=1
    ):
        position = stabilized.source_ids.index(str(index - 1))
        assert stabilized.pitch[position] == pytest.approx((x, y), abs=1e-4)
    outside_index = stabilized.source_ids.index("9")
    assert stabilized.pitch[outside_index] == pytest.approx((outside_x, outside_y), abs=1e-3)

    fallback = dataset.frames[50]
    assert fallback.homography is None
    for row in range(fallback.count):
        assert fallback.pitch[row] == pytest.approx((20.0, 10.0))


def test_loader_backfills_short_leading_stretch(tmp_path: Path) -> None:
    views = [pitch_to_image(tx=4.0 * index) for index in range(4)]
    frames = {}
    for index in range(3):
        keypoints = subset_keypoints(keypoints_for(views[index]), SPARSE_LABELS)
        players = {
            str(player_id): _player_entry(u, v, (1.0, 1.0))
            for player_id, (u, v) in enumerate(probe_pixels(views[index]), start=1)
        }
        frames[index] = reference_frame({"Player": players}, keypoints=keypoints)
    players = {
        str(player_id): _player_entry(u, v, (1.0, 1.0))
        for player_id, (u, v) in enumerate(probe_pixels(views[3]), start=1)
    }
    frames[3] = reference_frame({"Player": players}, keypoints=keypoints_for(views[3]))
    json_path, _ = write_detection_file(tmp_path, frames)
    dataset = load_reference_detections(json_path)
    assert dataset.warnings == ()
    for index in range(4):
        frame = dataset.frames[index]
        assert frame.homography is not None
        for (x, y), (u, v) in zip(PROBE_PITCH, probe_pixels(views[index]), strict=True):
            world = frame.homography.image_to_pitch_point(u, v)
            assert world is not None
            assert math.hypot(world[0] - x, world[1] - y) <= 0.5
