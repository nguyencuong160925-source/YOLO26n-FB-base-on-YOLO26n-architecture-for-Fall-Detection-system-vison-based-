from dataclasses import dataclass, field
from math import tau

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml


BYTE_TRACK_CONFIG = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
DETECTION_CONFIDENCE_FLOOR = BYTE_TRACK_CONFIG.track_low_thresh


@dataclass
class PersonDetection:
    bbox: tuple[float, float, float, float]
    status: str | None
    conf: float | None
    keypoints: np.ndarray | None = None
    track_id: int | None = None


class OneEuroBoxFilter:
    """Smooth normalized center and size using the camera's timestamps."""

    def __init__(self):
        self.timestamp = None
        self.measurement = None
        self.smoothed = None
        self.velocity = None

    @staticmethod
    def _alpha(cutoff, dt):
        weight = tau * cutoff * dt
        return weight / (1.0 + weight)

    def update(self, measurement, timestamp):
        if self.timestamp is None:
            self.smoothed = measurement
            self.velocity = np.zeros_like(measurement)
        else:
            dt = timestamp - self.timestamp
            if dt <= 0:
                return self.smoothed
            velocity_weight = self._alpha(1.0, dt)
            velocity = (measurement - self.measurement) / dt
            self.velocity += velocity_weight * (velocity - self.velocity)
            cutoff = 1.5 + 10.0 * np.abs(self.velocity)
            self.smoothed = self.smoothed + self._alpha(cutoff, dt) * (measurement - self.smoothed)

        self.timestamp = timestamp
        self.measurement = measurement
        return self.smoothed


@dataclass
class TrackState:
    box_filter: OneEuroBoxFilter = field(default_factory=OneEuroBoxFilter)
    status: str | None = None
    last_frame: int = 0
    candidate: tuple[str, float] | None = None
    candidate_start: float = 0.0
    candidate_frames: int = 0

    def observe(self, label, score, threshold, frame_id, timestamp):
        if frame_id != self.last_frame + 1:
            self.candidate = None
        self.last_frame = frame_id

        accepted = score >= threshold
        if not accepted or label == self.status:
            self.candidate = None
            return accepted

        candidate = (label, threshold)
        if candidate != self.candidate:
            self.candidate = candidate
            self.candidate_start = timestamp
            self.candidate_frames = 0
        self.candidate_frames += 1

        elapsed = timestamp - self.candidate_start
        if label == "FALL":
            confirmed = self.candidate_frames >= 2
        elif self.status == "FALL":
            confirmed = elapsed >= 0.5
        else:
            confirmed = self.status is None or elapsed >= 0.25

        if confirmed:
            self.status = label
            self.candidate = None
        return accepted


class PersonTracker:
    def __init__(self):
        self.tracker = BYTETracker(BYTE_TRACK_CONFIG)
        self.states = {}

    def reset(self):
        self.tracker.reset()
        self.states.clear()

    def update(self, boxes, timestamp, labels, thresholds):
        matches = self.tracker.update(boxes)
        frame_id = self.tracker.frame_id
        self.states = {
            track_id: state for track_id, state in self.states.items()
            if frame_id - state.last_frame <= self.tracker.max_frames_lost
        }
        if len(matches) == 0:
            return []

        height, width = boxes.orig_shape
        scale = np.array([width, height, width, height], dtype=float)
        measurements = boxes.xywh
        scores = boxes.conf
        classes = boxes.cls
        detections = []

        # ByteTrack returns the index of each matched YOLO detection with its ID.
        for _, _, _, _, track_id, _, _, detection_index in matches:
            track_id = int(track_id)
            index = int(detection_index)
            state = self.states.get(track_id)
            if state is None:
                state = self.states[track_id] = TrackState()

            label = labels[int(classes[index])]
            score = float(scores[index])
            threshold = thresholds[label]
            accepted = state.observe(label, score, threshold, frame_id, timestamp)
            center_x, center_y, box_width, box_height = state.box_filter.update(
                measurements[index] / scale, timestamp,
            ) * scale
            if not accepted:
                continue

            bbox = (
                max(0.0, center_x - box_width / 2),
                max(0.0, center_y - box_height / 2),
                min(width - 1, center_x + box_width / 2),
                min(height - 1, center_y + box_height / 2),
            )
            detections.append(PersonDetection(
                bbox=bbox,
                status=state.status,
                conf=score if label == state.status else None,
                track_id=track_id,
            ))
        return detections
