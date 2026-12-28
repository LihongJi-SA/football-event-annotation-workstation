"""Shared feature engineering and inference helpers for the xG model.

The training script (``train_xg.py``) and the CLI runner (``predict_xg.py``)
This is a copy of the project's training/inference module.  The bundle CLI
(``xg_predict.py``) imports it so that the feature definitions are derived in
exactly one place.

The numeric feature definitions mirror the original notebook
(``data/notebooks/feature_analysis.ipynb``, cells 11-12), with two deliberate
fixes:

* ``nearest_opponent_distance`` is computed per shot.  In the notebook the
  variable holding the running minimum was never reset between rows, so the
  trained column was a cross-row running minimum (0 for almost every shot).
  Per-shot values are the only values a scorer can compute for a single shot,
  so the retrained model uses them.
* All geometry is expressed on a 105 x 68 metre pitch.  Every input coordinate
  must already be in this system; out-of-range coordinates are rejected.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Pitch geometry (105 x 68 metres)
# ---------------------------------------------------------------------------
#
# The model works exclusively in a 105 x 68 metre pitch coordinate system:
#
#     x = 0 (own goal line)   -> 105 (attacking goal line)
#     y = 0 (touchline)       ->  68 (opposite touchline)
#
# Every distance feature is therefore in metres and every angle in degrees of
# the real 105 x 68 pitch.

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
PITCH_CENTER_Y = PITCH_WIDTH / 2.0
GOAL_WIDTH = 7.32  # regulation goal width in metres

# The attacking goal: a 7.32 m goal centred on the 105 m goal line.
GOAL_CENTER = np.array([PITCH_LENGTH, PITCH_CENTER_Y])  # (105, 34)
GOAL_POST_TOP = np.array([PITCH_LENGTH, PITCH_CENTER_Y - GOAL_WIDTH / 2.0])  # (105, 30.34)
GOAL_POST_BOTTOM = np.array([PITCH_LENGTH, PITCH_CENTER_Y + GOAL_WIDTH / 2.0])  # (105, 37.66)

# The freeze-frame features use the same physical goal.  (The notebook used a
# goal-line offset of 0.5; that quirk is not carried over.)
FRAME_GOAL_CENTER = GOAL_CENTER
FRAME_GOAL_TOP = GOAL_POST_TOP
FRAME_GOAL_BOTTOM = GOAL_POST_BOTTOM

# Stored in the preprocessor so an inference caller can see which coordinate
# system the model expects.
PITCH_SPEC = {
    "name": "105x68",
    "length": PITCH_LENGTH,
    "width": PITCH_WIDTH,
    "units": "metres",
    "goal_center": [float(v) for v in GOAL_CENTER],
    "goal_posts": [
        [float(v) for v in GOAL_POST_TOP],
        [float(v) for v in GOAL_POST_BOTTOM],
    ],
    "goal_width": GOAL_WIDTH,
}

# Fallbacks used when the freeze frame contains no goalkeeper.  100 m is beyond
# any realistic goalkeeper distance on a 105 x 68 pitch (diagonal ~125 m).
NO_GOALKEEPER_DISTANCE = 100.0
NO_GOALKEEPER_CENTER_ANGLE = 90.0
NO_GOALKEEPER_SIDE_ANGLE = 0.0

# Fallback when the freeze frame contains no players at all.
NO_PLAYER_DISTANCE = 100.0

# ---------------------------------------------------------------------------
# Automatic situation floors
# ---------------------------------------------------------------------------
#
# The booster is calibrated on the training population, but its tails are
# compressed: very tight-angle shots and shots from outside roughly 30 yards
# come out below the typical ranges quoted for those situations, and a
# close-range shot into a clear goal can land below the usual 0.70-0.99 range
# when the freeze frame is sparse.  A second, increase-only layer raises those
# probabilities to the lower bound of the reference range.  It never lowers a
# prediction.
#
# The situations are described from model features alone (distance, angle,
# block/opponent counts, under_pressure), so the layer also works for
# precomputed-feature rows that carry no coordinates.  Each rule is the *lower*
# end of a typical range:
#
#     long range (about 30 yards)        0.01 - 0.08
#     tight angle / contested            0.05 - 0.25
#     close-range tap-in / open goal     0.70 - 0.99
#
# A preprocessor artifact may override any floor or threshold with a
# ``situations`` block, for example ``{"enabled": false}`` to turn it off.
DEFAULT_SITUATION_RULES: dict[str, dict[str, Any]] = {
    "open_goal": {
        "floor": 0.70,
        "require_no_goalkeeper": True,
        "max_distance": 6.0,
        "max_in_block": 0,
        "max_opponent_in_2meter": 0,
    },
    "tap_in": {
        "floor": 0.70,
        "max_distance": 4.0,
        "min_angle": 30.0,
        "max_in_block": 1,
        "max_opponent_in_2meter": 0,
    },
    "tight_angle": {
        "floor": 0.05,
        "max_angle": 10.0,
        "max_distance": 35.0,
    },
    "contested": {
        "floor": 0.05,
    },
    "long_range": {
        "floor": 0.01,
        "min_distance": 27.432,  # 30 yards
    },
}

DEFAULT_SITUATIONS: dict[str, Any] = {
    "enabled": True,
    "rules": DEFAULT_SITUATION_RULES,
}


def normalize_situations(spec: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and complete a ``situations`` block from a preprocessor.

    Missing rules/thresholds fall back to :data:`DEFAULT_SITUATIONS`; unknown
    option names are rejected so a typo cannot silently disable a floor.
    ``None`` means "use the defaults", which is also what an older artifact
    without the block gets.
    """
    if spec is None:
        spec = {}
    if not isinstance(spec, Mapping):
        raise ValueError("preprocessor 'situations' must be an object")
    enabled = spec.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"situations.enabled must be true/false, got {enabled!r}")

    raw_rules = spec.get("rules", {})
    if not isinstance(raw_rules, Mapping):
        raise ValueError("situations.rules must be an object")
    unknown_rules = set(raw_rules) - set(DEFAULT_SITUATION_RULES)
    if unknown_rules:
        raise ValueError(
            "unknown situation rule(s): "
            f"{sorted(unknown_rules)} (allowed: {sorted(DEFAULT_SITUATION_RULES)})"
        )

    rules: dict[str, dict[str, Any]] = {}
    for name, defaults in DEFAULT_SITUATION_RULES.items():
        override = raw_rules.get(name, {})
        if not isinstance(override, Mapping):
            raise ValueError(f"situations.rules.{name} must be an object")
        unknown_options = set(override) - set(defaults)
        if unknown_options:
            raise ValueError(
                f"unknown option(s) for situation {name!r}: {sorted(unknown_options)}"
            )
        rule = {**defaults, **override}
        floor = rule["floor"]
        if isinstance(floor, bool) or not isinstance(floor, (int, float)):
            raise ValueError(f"situation {name!r} floor must be a number, got {floor!r}")
        if not 0.0 < float(floor) < 1.0:
            raise ValueError(
                f"situation {name!r} floor must be between 0 and 1, got {floor!r}"
            )
        for option, value in rule.items():
            if option == "floor":
                continue
            if option == "require_no_goalkeeper":
                if not isinstance(value, bool):
                    raise ValueError(
                        f"situation {name!r} option {option!r} must be true/false, "
                        f"got {value!r}"
                    )
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"situation {name!r} option {option!r} must be numeric, got {value!r}"
                )
            if not math.isfinite(float(value)):
                raise ValueError(
                    f"situation {name!r} option {option!r} must be finite, got {value!r}"
                )
        rules[name] = rule

    return {"enabled": enabled, "rules": rules}


def _situation_matches(record: Mapping[str, Any], name: str, rule: Mapping[str, Any]) -> bool:
    """True when one shot record falls in the named situation."""
    distance = float(record["shot_distance"])
    angle = float(record["shot_angle"])

    if name == "open_goal":
        if rule.get("require_no_goalkeeper", True) and float(
            record["goalkeeper_distance"]
        ) < NO_GOALKEEPER_DISTANCE - 1e-9:
            return False
        return (
            distance <= float(rule["max_distance"])
            and float(record["in_block_opponent"]) <= float(rule["max_in_block"])
            and float(record["opponent_in_2meter"])
            <= float(rule["max_opponent_in_2meter"])
        )
    if name == "tap_in":
        return (
            distance <= float(rule["max_distance"])
            and angle >= float(rule["min_angle"])
            and float(record["in_block_opponent"]) <= float(rule["max_in_block"])
            and float(record["opponent_in_2meter"])
            <= float(rule["max_opponent_in_2meter"])
        )
    if name == "tight_angle":
        return angle <= float(rule["max_angle"]) and distance <= float(rule["max_distance"])
    if name == "contested":
        return as_bool(record.get("under_pressure"), "under_pressure") or float(
            record.get("opponent_in_2meter", 0.0)
        ) >= 1.0
    if name == "long_range":
        return distance >= float(rule["min_distance"])
    raise ValueError(f"unknown situation rule {name!r}")


def _apply_situation_floors(
    probability: float,
    record: Mapping[str, Any],
    situations: Mapping[str, Any],
) -> tuple[float, list[str]]:
    """Raise one probability to the applicable situation floors.

    Returns ``(probability, applied_rule_names)``.  The highest applicable
    floor wins; a probability already above every floor is returned unchanged.
    """
    if not situations.get("enabled", True):
        return float(probability), []

    result = float(probability)
    applied: list[str] = []
    for name, rule in situations["rules"].items():
        floor = float(rule["floor"])
        if result >= floor:
            continue
        if _situation_matches(record, name, rule):
            result = floor
            applied.append(name)
    return result, applied


def apply_situation_floors(
    probability: float,
    record: Mapping[str, Any],
    situations: Mapping[str, Any] | None = None,
) -> tuple[float, list[str]]:
    """Public wrapper around the increase-only situation floors.

    ``situations`` is a ``situations`` block as stored in the preprocessor;
    ``None`` uses the defaults.  See :data:`DEFAULT_SITUATION_RULES`.
    """
    return _apply_situation_floors(probability, record, normalize_situations(situations))

NUMERIC_FEATURES = [
    "shot_distance",
    "shot_angle",
    "nearest_opponent_distance",
    "goalkeeper_distance",
    "goalkeeper_center_angle",
    "goalkeeper_side_angle",
    "in_block_opponent",
    "opponent_in_2meter",
]

CATEGORICAL_FEATURES = ["shot_body_part", "play_pattern", "shot_technique"]

BOOLEAN_FEATURES = ["under_pressure", "shot_first_time"]

FRAME_FEATURES = [
    "opponent_in_2meter",
    "goalkeeper_distance",
    "goalkeeper_center_angle",
    "goalkeeper_side_angle",
    "in_block_opponent",
    "nearest_opponent_distance",
]


# ---------------------------------------------------------------------------
# Small parsing helpers
# ---------------------------------------------------------------------------


def as_float(value: Any, field: str) -> float:
    """Convert a CSV/JSON value to float, rejecting missing values."""
    if value is None:
        raise ValueError(f"missing value for required feature {field!r}")
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            raise ValueError(f"empty value for required feature {field!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"feature {field!r} must be numeric, got {value!r}") from exc
    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"feature {field!r} must be finite, got {value!r}")
    return number


def as_bool(value: Any, field: str = "") -> bool:
    """Interpret booleans the way pandas/JSON/CSV users write them."""
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if math.isnan(float(value)):
            return False
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "t", "1", "1.0", "yes", "y"}:
            return True
        if text in {"false", "f", "0", "0.0", "no", "n", "", "nan", "none"}:
            return False
    raise ValueError(f"feature {field!r} must be boolean, got {value!r}")


def as_sequence(value: Any, field: str) -> Sequence[Any]:
    """Parse a list, a JSON-encoded list, or a comma-separated string."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    if value is None:
        raise ValueError(f"missing value for {field!r}")
    if isinstance(value, str):
        text = value.strip()
        if text == "" or text.lower() == "nan":
            raise ValueError(f"missing value for {field!r}")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return parsed
        parts = [part.strip() for part in text.split(",") if part.strip() != ""]
        if parts:
            return parts
    raise ValueError(f"{field!r} must be a list or a JSON array, got {value!r}")


def _xy(value: Any, field: str) -> np.ndarray:
    seq = as_sequence(value, field)
    if len(seq) < 2:
        raise ValueError(f"{field!r} must have at least two coordinates, got {value!r}")
    return np.array([as_float(seq[0], field), as_float(seq[1], field)], dtype=float)


# ---------------------------------------------------------------------------
# Geometry helpers (notebook cell 11)
# ---------------------------------------------------------------------------


def angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle in radians between two vectors; 0.0 when either is degenerate."""
    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if norm1 < 1e-12 or norm2 < 1e-12:
        return 0.0
    cos_theta = float(np.dot(v1, v2)) / (norm1 * norm2)
    return float(np.arccos(np.clip(cos_theta, -1.0, 1.0)))


def is_vector_between(v: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    angle_ab = angle_between(a, b)
    angle_av = angle_between(a, v)
    angle_bv = angle_between(b, v)
    return angle_av <= angle_ab and angle_bv <= angle_ab


def shot_distance_from_location(location: Sequence[float]) -> float:
    """Distance in metres from a 105 x 68 shot location to the goal centre (105, 34)."""
    loc = _xy(location, "location")
    return float(np.linalg.norm(loc - GOAL_CENTER))


def shot_angle_from_location(location: Sequence[float]) -> float:
    """Angle in degrees subtended by the 7.32 m goal at a 105 x 68 shot location."""
    loc = _xy(location, "location")
    return float(np.degrees(angle_between(GOAL_POST_TOP - loc, GOAL_POST_BOTTOM - loc)))


def _goalkeeper_center_angle(position: np.ndarray) -> float:
    vec1 = position - FRAME_GOAL_CENTER
    vec2 = np.array([-1.0, 0.0])
    return float(np.degrees(angle_between(vec1, vec2)))


def _goalkeeper_side_angle(position: np.ndarray) -> float:
    vec1 = position - FRAME_GOAL_BOTTOM
    vec2 = position - FRAME_GOAL_TOP
    return float(np.degrees(angle_between(vec1, vec2)))


# ---------------------------------------------------------------------------
# Freeze-frame parsing
# ---------------------------------------------------------------------------


def _player_position(player: Mapping[str, Any]) -> np.ndarray:
    for key in ("player_pos", "location"):
        if player.get(key) is not None:
            return _xy(player[key], key)
    raise ValueError("freeze-frame player has no 'player_pos' or 'location'")


def _player_is_teammate(player: Mapping[str, Any]) -> bool:
    if "is_teammate" in player and player["is_teammate"] is not None:
        return as_bool(player["is_teammate"], "is_teammate")
    if "teammate" in player and player["teammate"] is not None:
        return as_bool(player["teammate"], "teammate")
    return False


def _player_is_goalkeeper(player: Mapping[str, Any]) -> bool:
    if "is_goalkeeper" in player and player["is_goalkeeper"] is not None:
        return as_bool(player["is_goalkeeper"], "is_goalkeeper")
    position = player.get("position")
    if isinstance(position, Mapping):
        return str(position.get("name", "")).lower() == "goalkeeper"
    return False


def normalize_freeze_frame(frames: Any) -> list[Mapping[str, Any]]:
    """Return the freeze frame as a list, accepting parsed JSON or player dicts."""
    if frames is None:
        raise ValueError("missing value for 'shot_freeze_frame'")
    if isinstance(frames, str):
        return as_sequence(frames, "shot_freeze_frame")  # type: ignore[return-value]
    if isinstance(frames, (list, tuple)):
        return list(frames)
    raise ValueError(f"'shot_freeze_frame' must be a list or JSON array, got {type(frames).__name__}")


# ---------------------------------------------------------------------------
# Pitch validation
# ---------------------------------------------------------------------------


def check_pitch_bounds(point: np.ndarray, label: str) -> None:
    """Raise when a coordinate cannot plausibly belong to a 105 x 68 pitch."""
    x, y = float(point[0]), float(point[1])
    if -1.0 <= x <= PITCH_LENGTH + 1.0 and -1.0 <= y <= PITCH_WIDTH + 1.0:
        return
    raise ValueError(
        f"{label} {[x, y]} lies outside a 105 x 68 metre pitch. "
        "All input coordinates must already be in the 105 x 68 metre system."
    )


def compute_frame_features(location: Sequence[float], frames: Any) -> dict[str, float]:
    """Derive the six freeze-frame features for one shot.

    ``location`` and the freeze frame must already be in 105 x 68 metre
    coordinates.  Mirrors notebook cell 12, including its conventions:
      * ``opponent_in_2meter`` counts non-teammate, non-goalkeeper players
        within 2 metres of the shot.
      * ``in_block_opponent`` counts every player inside the cone from the
        shot to the goal (teammates and goalkeeper included).
      * ``nearest_opponent_distance`` is the distance to the nearest player of
        either team (despite the name).  Fixed to be per shot.
    """
    loc = _xy(location, "location")
    frame = normalize_freeze_frame(frames)

    opponent_in_2meter = 0
    in_block_opponent = 0
    nearest_distance = math.inf
    goalkeeper: tuple[float, float, float] | None = None

    for player in frame:
        if not isinstance(player, Mapping):
            raise ValueError(f"freeze-frame player must be an object, got {player!r}")
        position = _player_position(player)
        distance = float(np.linalg.norm(loc - position))
        nearest_distance = min(nearest_distance, distance)

        teammate = _player_is_teammate(player)
        goalkeeper_flag = _player_is_goalkeeper(player)

        if not teammate and not goalkeeper_flag and distance < 2.0:
            opponent_in_2meter += 1

        if not teammate and goalkeeper_flag:
            goalkeeper = (
                distance,
                _goalkeeper_center_angle(position),
                _goalkeeper_side_angle(position),
            )

        if is_vector_between(position - loc, FRAME_GOAL_BOTTOM - loc, FRAME_GOAL_TOP - loc):
            in_block_opponent += 1

    if goalkeeper is None:
        gk_distance = NO_GOALKEEPER_DISTANCE
        gk_center = NO_GOALKEEPER_CENTER_ANGLE
        gk_side = NO_GOALKEEPER_SIDE_ANGLE
    else:
        gk_distance, gk_center, gk_side = goalkeeper

    return {
        "opponent_in_2meter": float(opponent_in_2meter),
        "goalkeeper_distance": float(gk_distance),
        "goalkeeper_center_angle": float(gk_center),
        "goalkeeper_side_angle": float(gk_side),
        "in_block_opponent": float(in_block_opponent),
        "nearest_opponent_distance": float(
            NO_PLAYER_DISTANCE if math.isinf(nearest_distance) else nearest_distance
        ),
    }


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------


class XGPreprocessor:
    """Turns raw shot records into the exact matrix the model was trained on."""

    def __init__(self, spec: Mapping[str, Any]):
        self.spec = dict(spec)
        self.numeric = list(spec["numeric"])
        self.categorical = list(spec["categorical"])
        self.boolean = list(spec.get("boolean", BOOLEAN_FEATURES))
        self.feature_order = list(spec["feature_order"])
        self.calibration = spec.get("calibration") or {"type": "none"}
        self.pitch = spec.get("pitch") or {}
        self.situations = normalize_situations(spec.get("situations"))
        self._validate()

    @classmethod
    def load(cls, path: str | Path) -> "XGPreprocessor":
        with open(path, "r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    def _validate(self) -> None:
        expected = len(self.numeric)
        expected += sum(len(entry["categories"]) for entry in self.categorical)
        expected += len(self.boolean)
        if expected != len(self.feature_order):
            raise ValueError(
                "preprocessor is inconsistent: "
                f"{expected} generated columns but {len(self.feature_order)} feature_order entries"
            )
        # Feature geometry is hard-coded in this module for the 105 x 68 pitch.
        # Refuse an artifact trained on another pitch rather than silently
        # scoring shots with the wrong geometry.
        if self.pitch.get("name") != PITCH_SPEC["name"]:
            found = self.pitch.get("name", "none (legacy artifact)")
            raise ValueError(
                f"preprocessor pitch is {found!r}, but this code computes features "
                "on a 105x68 pitch. Retrain with train_xg.py to produce a "
                "105x68 artifact; legacy artifacts are not compatible."
            )

    def transform_one(self, raw: Mapping[str, Any]) -> tuple[np.ndarray, list[str]]:
        """Return (row_vector, warnings) for a single raw shot record."""
        warnings: list[str] = []
        row: list[float] = []

        for entry in self.numeric:
            name = entry["name"]
            value = as_float(raw.get(name), name)
            row.append((value - float(entry["mean"])) / float(entry["scale"]))

        for entry in self.categorical:
            name = entry["name"]
            categories = list(entry["categories"])
            if raw.get(name) is None:
                raise ValueError(f"missing value for required feature {name!r}")
            value = raw[name]
            if isinstance(value, str):
                value = value.strip()
            if value not in categories:
                warnings.append(
                    f"unknown {name} {value!r}; treated as all zeros "
                    f"(allowed: {', '.join(categories)})"
                )
            else:
                one_hot = [0.0] * len(categories)
                one_hot[categories.index(value)] = 1.0
                row.extend(one_hot)
                continue
            row.extend([0.0] * len(categories))

        for name in self.boolean:
            row.append(1.0 if as_bool(raw.get(name), name) else 0.0)

        vector = np.asarray(row, dtype=np.float32)
        return vector, warnings

    def transform_batch(
        self, raws: Iterable[Mapping[str, Any]]
    ) -> tuple[np.ndarray, list[list[str]]]:
        rows: list[np.ndarray] = []
        all_warnings: list[list[str]] = []
        for raw in raws:
            vector, warnings = self.transform_one(raw)
            rows.append(vector)
            all_warnings.append(warnings)
        if not rows:
            return np.empty((0, len(self.feature_order)), dtype=np.float32), []
        return np.vstack(rows), all_warnings


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------


class XGModel:
    """Loads the XGBoost booster plus the JSON preprocessor."""

    def __init__(self, booster: Any, preprocessor: XGPreprocessor):
        self.booster = booster
        self.preprocessor = preprocessor
        model_features = int(booster.get_booster().num_features())
        if model_features != len(preprocessor.feature_order):
            raise ValueError(
                "model/preprocessor mismatch: model expects "
                f"{model_features} features, preprocessor defines "
                f"{len(preprocessor.feature_order)}"
            )

    @classmethod
    def load(
        cls,
        preprocessor_path: str | Path,
        model_path: str | Path | None = None,
    ) -> "XGModel":
        import xgboost as xgb

        preprocessor_path = Path(preprocessor_path)
        preprocessor = XGPreprocessor.load(preprocessor_path)
        if model_path is None:
            model_path = preprocessor_path.parent / preprocessor.spec.get(
                "model_file", "xG_xgb.json"
            )
        booster = xgb.XGBClassifier()
        booster.load_model(str(model_path))
        return cls(booster, preprocessor)

    def predict_batch(self, raws: Sequence[Mapping[str, Any]]) -> np.ndarray:
        probabilities, _ = self.predict_batch_with_warnings(raws)
        return probabilities

    def predict_batch_with_warnings(
        self, raws: Sequence[Mapping[str, Any]]
    ) -> tuple[np.ndarray, list[list[str]]]:
        """Score records with the booster and apply situation floors."""
        raws = list(raws)
        if not raws:
            return np.empty(0, dtype=float), []

        matrix, warnings = self.preprocessor.transform_batch(raws)
        raw_probabilities = self.booster.predict_proba(matrix)[:, 1].astype(float)
        scores = self._calibrate(raw_probabilities)
        probabilities = np.empty(len(raws), dtype=float)

        for index in range(len(raws)):
            score, applied = _apply_situation_floors(
                scores[index], raws[index], self.preprocessor.situations
            )
            probabilities[index] = score
            for situation in applied:
                floor = self.preprocessor.situations["rules"][situation]["floor"]
                warnings[index].append(
                    f"situation xG floor applied: {situation} -> {floor:.2f}"
                )

        return probabilities, warnings

    def predict(self, raw: Mapping[str, Any]) -> float:
        return float(self.predict_batch([raw])[0])

    def _calibrate(self, probabilities: np.ndarray) -> np.ndarray:
        calibration = self.preprocessor.calibration
        if calibration.get("type") != "sigmoid":
            return probabilities
        eps = 1e-7
        p = np.clip(probabilities, eps, 1.0 - eps)
        logits = np.log(p / (1.0 - p))
        z = float(calibration["coef"]) * logits + float(calibration["intercept"])
        return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Raw shot record builder (CSV -> model inputs)
# ---------------------------------------------------------------------------


def build_shot_record(row: Mapping[str, Any]) -> dict[str, Any]:
    """Build a model input record from one CSV row.

    ``location`` and every ``shot_freeze_frame`` player position must be in the
    model's 105 x 68 metre system; out-of-range coordinates are rejected.

    Accepts (a) precomputed freeze-frame feature columns, or (b) ``location``
    plus ``shot_freeze_frame`` so the features can be derived.  When
    ``location`` is supplied, ``shot_distance`` and ``shot_angle`` are always
    derived from it (supplied values are ignored).  Supplied freeze-frame
    feature columns are assumed to already be in 105 x 68 units and are used
    as-is.
    """
    record: dict[str, Any] = {}

    for name in CATEGORICAL_FEATURES:
        if row.get(name) is None or (isinstance(row.get(name), float) and math.isnan(row.get(name))):
            raise ValueError(f"missing required column {name!r}")
        record[name] = row[name]

    record["under_pressure"] = as_bool(row.get("under_pressure"), "under_pressure")
    record["shot_first_time"] = as_bool(row.get("shot_first_time"), "shot_first_time")

    has_location = row.get("location") is not None and not (
        isinstance(row.get("location"), float) and math.isnan(row.get("location"))
    )
    location = None

    if has_location:
        location = _xy(row["location"], "location")
        check_pitch_bounds(location, "location")
        record["shot_distance"] = shot_distance_from_location(location)
        record["shot_angle"] = shot_angle_from_location(location)
    else:
        for name in ("shot_distance", "shot_angle"):
            if row.get(name) is not None and not (
                isinstance(row.get(name), float) and math.isnan(row.get(name))
            ):
                record[name] = as_float(row[name], name)

    provided = {}
    for name in FRAME_FEATURES:
        value = row.get(name)
        if value is not None and not (isinstance(value, float) and math.isnan(value)):
            provided[name] = as_float(value, name)
    record.update(provided)

    missing_frame = [name for name in FRAME_FEATURES if name not in provided]
    if missing_frame:
        if location is None:
            raise ValueError(
                "cannot derive freeze-frame features: provide all of "
                f"{FRAME_FEATURES} or provide 'location' and 'shot_freeze_frame'; "
                f"missing {missing_frame}"
            )
        frames = row.get("shot_freeze_frame")
        if frames is None or (isinstance(frames, float) and math.isnan(frames)):
            raise ValueError(
                "cannot derive freeze-frame features: missing 'shot_freeze_frame'; "
                f"missing {missing_frame}"
            )
        for player in normalize_freeze_frame(frames):
            if not isinstance(player, Mapping):
                raise ValueError(f"freeze-frame player must be an object, got {player!r}")
            check_pitch_bounds(_player_position(player), "freeze-frame player position")
        computed = compute_frame_features(location, frames)
        for name in missing_frame:
            record[name] = computed[name]

    for name in ("shot_distance", "shot_angle"):
        if name not in record:
            raise ValueError(
                f"missing {name!r}: provide it or provide 'location' to derive it"
            )

    return record
