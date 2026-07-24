"""OpenCV visualization for graph routes and live navigation state."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin

import cv2 as cv
import networkx as nx
import numpy as np

from cog_avoidance import AvoidanceState
from coordinate_detector import DetectionResult
from navigation import ControlCommand, Point, Route, game_heading_to_math


def draw_gap_strip(
    image: np.ndarray,
    *,
    gaps,
    target_bearing: float,
    hold_turn: bool,
    x: int,
    y: int,
    width: int,
) -> int:
    """The gap planner's bearing histogram as a horizontal strip.

    Bearings run left-to-right from +span (steer left) to -span (steer
    right), matching the game frame's screen space: a cog on the right half
    of the frame blocks the right half of the strip. Free gaps are green,
    blocked bearings red, the white tick is dead ahead, and the amber marker
    is the planner's chosen target bearing. Shared by the live dashboard's
    cog panel and the replay overlays (which pass the recorded summary
    values). Returns the vertical space consumed (0 for legacy states with
    no gap data).
    """
    gaps = tuple(tuple(gap) for gap in (gaps or ()))
    if not gaps and not hold_turn:
        return 0  # pre-gap-planner state (old recordings, fixtures)
    height = 12
    span = 100.0
    target = float(target_bearing or 0.0)
    for low, high in gaps:
        span = max(span, abs(low), abs(high))
    span = max(span, abs(target))

    def to_x(bearing: float) -> int:
        fraction = (span - bearing) / (2.0 * span)
        return x + round(fraction * (width - 1))

    cv.rectangle(image, (x, y), (x + width - 1, y + height), (48, 48, 168), -1)
    for low, high in gaps:
        cv.rectangle(
            image,
            (to_x(high), y),
            (to_x(low), y + height),
            (72, 168, 72),
            -1,
        )
    center_x = to_x(0.0)
    cv.line(image, (center_x, y - 2), (center_x, y + height + 2), (235, 238, 242), 1)
    target_x = to_x(target)
    cv.line(image, (target_x, y - 2), (target_x, y + height + 2), (0, 165, 255), 2)
    for label, label_x in (("L", x + 2), ("R", x + width - 12)):
        cv.putText(
            image,
            label,
            (label_x, y + height - 2),
            cv.FONT_HERSHEY_SIMPLEX,
            0.35,
            (210, 214, 220),
            1,
            cv.LINE_AA,
        )
    return height + 10


@dataclass(frozen=True)
class Viewport:
    minimum_x: float
    maximum_y: float
    scale: float
    margin: int

    def transform(self, point: Point) -> tuple[int, int]:
        return (
            round(self.margin + (point[0] - self.minimum_x) * self.scale),
            round(self.margin + (self.maximum_y - point[1]) * self.scale),
        )

    def inverse(self, point: tuple[int, int]) -> Point:
        """Convert a graph-panel pixel back into a world coordinate."""
        return (
            self.minimum_x + (point[0] - self.margin) / self.scale,
            self.maximum_y - (point[1] - self.margin) / self.scale,
        )


class GraphVisualizer:
    def __init__(
        self,
        graph: nx.Graph,
        *,
        width: int = 1840,
        height: int = 720,
        margin: int = 55,
        graph_width: int = 720,
        coordinate_width: int = 400,
    ) -> None:
        self.graph = graph
        self.width = width
        self.height = height
        self.graph_width = graph_width
        self.coordinate_width = coordinate_width
        self.margin = margin
        self._recalculate_viewport()
        self._base = self._draw_base()

    def _recalculate_viewport(self) -> None:
        positions = [tuple(data["pos"]) for _, data in self.graph.nodes(data=True)]
        if not positions:
            positions = [(0.0, 0.0), (1.0, 1.0)]
        xs = [point[0] for point in positions]
        ys = [point[1] for point in positions]
        span_x = max(max(xs) - min(xs), 1.0)
        span_y = max(max(ys) - min(ys), 1.0)
        scale = min(
            (self.graph_width - 2 * self.margin) / span_x,
            (self.height - 2 * self.margin) / span_y,
        )
        self.viewport = Viewport(min(xs), max(ys), scale, self.margin)

    def refresh(self, *, recalculate_viewport: bool = False) -> None:
        """Redraw cached graph geometry after an editor mutation."""
        if recalculate_viewport:
            self._recalculate_viewport()
        self._base = self._draw_base()

    def _draw_base(self) -> np.ndarray:
        image = np.full((self.height, self.width, 3), (30, 32, 38), np.uint8)
        for left, right in self.graph.edges:
            cv.line(
                image,
                self.viewport.transform(tuple(self.graph.nodes[left]["pos"])),
                self.viewport.transform(tuple(self.graph.nodes[right]["pos"])),
                (95, 100, 110),
                2,
                cv.LINE_AA,
            )
        for node, data in self.graph.nodes(data=True):
            point = self.viewport.transform(tuple(data["pos"]))
            label = data.get("label")
            node_type = data.get("type", "waypoint")
            avoid = data.get("avoid", False)
            if avoid:
                colour = (70, 70, 235)
            elif node_type == "tunnel":
                colour = (235, 200, 60)
            elif node_type == "door":
                colour = (90, 210, 90)
            else:
                colour = (185, 190, 200)

            if node_type == "door":
                cv.rectangle(
                    image,
                    (point[0] - 5, point[1] - 5),
                    (point[0] + 5, point[1] + 5),
                    colour,
                    -1,
                    cv.LINE_AA,
                )
            elif node_type == "tunnel":
                corners = np.array(
                    [
                        [point[0], point[1] - 7],
                        [point[0] - 6, point[1] + 5],
                        [point[0] + 6, point[1] + 5],
                    ]
                )
                cv.fillPoly(image, [corners], colour, cv.LINE_AA)
            else:
                cv.circle(
                    image, point, 5 if label else 3, colour, -1, cv.LINE_AA
                )
            if avoid:
                cv.line(
                    image,
                    (point[0] - 7, point[1] - 7),
                    (point[0] + 7, point[1] + 7),
                    (70, 70, 235),
                    2,
                    cv.LINE_AA,
                )
                cv.line(
                    image,
                    (point[0] - 7, point[1] + 7),
                    (point[0] + 7, point[1] - 7),
                    (70, 70, 235),
                    2,
                    cv.LINE_AA,
                )

            text = label or data.get("building")
            if text:
                cv.putText(
                    image,
                    str(text),
                    (point[0] + 7, point[1] - 7),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (225, 225, 230),
                    1,
                    cv.LINE_AA,
                )
        return image

    def _draw_route_areas(
        self,
        image: np.ndarray,
        route: Route,
        active_segment: int | None,
    ) -> None:
        """Shade edge rectangles and outline square junction areas."""
        overlay = image.copy()
        for index, area in enumerate(route.corridors):
            length = area.length
            if length <= 0.0:
                continue
            dx = (area.end[0] - area.start[0]) / length
            dy = (area.end[1] - area.start[1]) / length
            nx_, ny = -dy, dx
            polygon = np.array(
                [
                    self.viewport.transform(
                        (
                            area.start[0] + nx_ * area.left_width,
                            area.start[1] + ny * area.left_width,
                        )
                    ),
                    self.viewport.transform(
                        (
                            area.end[0] + nx_ * area.left_width,
                            area.end[1] + ny * area.left_width,
                        )
                    ),
                    self.viewport.transform(
                        (
                            area.end[0] - nx_ * area.right_width,
                            area.end[1] - ny * area.right_width,
                        )
                    ),
                    self.viewport.transform(
                        (
                            area.start[0] - nx_ * area.right_width,
                            area.start[1] - ny * area.right_width,
                        )
                    ),
                ],
                dtype=np.int32,
            )
            colour = (45, 115, 130) if index == active_segment else (45, 85, 55)
            cv.fillPoly(overlay, [polygon], colour, cv.LINE_AA)
        cv.addWeighted(overlay, 0.28, image, 0.72, 0.0, dst=image)

        for node_area in route.node_areas:
            cx, cy = node_area.center
            half = node_area.half_size
            top_left = self.viewport.transform((cx - half, cy + half))
            bottom_right = self.viewport.transform((cx + half, cy - half))
            cv.rectangle(
                image,
                top_left,
                bottom_right,
                (75, 115, 85),
                1,
                cv.LINE_AA,
            )

    @staticmethod
    def _format_coordinate(coordinate: dict[str, float] | None) -> str:
        if not coordinate:
            return "—"
        return "  ".join(
            f"{key}={coordinate[key]:.3f}"
            for key in ("x", "y", "z", "h")
            if key in coordinate
        )

    def _draw_coordinate_debug(
        self,
        image: np.ndarray,
        *,
        frame: np.ndarray | None,
        result: DetectionResult | None,
        raw_coordinate: dict[str, float] | None,
        smoothed_coordinate: dict[str, float] | None,
        key_state: dict[str, bool] | None,
        loop_ms: float | None,
    ) -> None:
        panel_x = self.graph_width + 14
        cv.line(
            image,
            (self.graph_width, 38),
            (self.graph_width, self.height),
            (80, 84, 94),
            1,
        )
        cv.putText(
            image,
            "COORDINATE DETECTOR",
            (panel_x, 61),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 238, 242),
            1,
            cv.LINE_AA,
        )
        if frame is None or result is None or result.roi is None:
            cv.putText(
                image,
                "Waiting for a captured coordinate panel...",
                (panel_x, 91),
                cv.FONT_HERSHEY_SIMPLEX,
                0.42,
                (130, 140, 155),
                1,
                cv.LINE_AA,
            )
            return

        x1, y1, x2, y2 = result.roi
        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            return
        for match in result.glyphs:
            x, y, w, h = match.bbox
            local_start = (x - x1, y - y1)
            local_end = (x - x1 + w, y - y1 + h)
            colour = (40, 220, 80) if match.score >= 0.75 else (40, 80, 245)
            cv.rectangle(crop, local_start, local_end, colour, 1)
            cv.putText(
                crop,
                match.character,
                (local_start[0], max(8, local_start[1] - 1)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.32,
                colour,
                1,
                cv.LINE_AA,
            )
        for baseline in result.baselines:
            local_y = baseline - y1
            cv.line(crop, (0, local_y), (crop.shape[1] - 1, local_y), (255, 180, 0), 1)
        for x, y, w, h in result.decimal_anchors:
            cv.rectangle(
                crop,
                (x - x1 - 2, y - y1 - 2),
                (x - x1 + w + 2, y - y1 + h + 2),
                (255, 0, 255),
                1,
            )

        panel_right = self.graph_width + self.coordinate_width
        preview_size = (min(360, crop.shape[1] * 2), crop.shape[0] * 2)
        crop_preview = cv.resize(crop, preview_size, interpolation=cv.INTER_NEAREST)
        px = panel_x + (panel_right - panel_x - preview_size[0]) // 2
        py = 72
        image[py : py + preview_size[1], px : px + preview_size[0]] = crop_preview
        cv.putText(
            image,
            "live crop  |  green=digit  magenta=decimal  blue=baseline",
            (panel_x, py + preview_size[1] + 17),
            cv.FONT_HERSHEY_SIMPLEX,
            0.34,
            (170, 178, 190),
            1,
            cv.LINE_AA,
        )

        mask = result.threshold_mask
        mask_bottom = py + preview_size[1] + 29
        if mask is not None:
            mask_preview = cv.resize(mask, preview_size, interpolation=cv.INTER_NEAREST)
            mask_preview = cv.cvtColor(mask_preview, cv.COLOR_GRAY2BGR)
            image[
                mask_bottom : mask_bottom + preview_size[1],
                px : px + preview_size[0],
            ] = mask_preview

        text_y = mask_bottom + preview_size[1] + 19
        keys = key_state or {}
        rows = (
            f"OCR:    {self._format_coordinate(raw_coordinate)}",
            f"smooth: {self._format_coordinate(smoothed_coordinate)}",
            f"lines:  {' | '.join(result.lines) if result.lines else '—'}",
            f"confidence={result.confidence:.3f}  loop={loop_ms:.1f} ms"
            if loop_ms is not None
            else f"confidence={result.confidence:.3f}",
            "keys: "
            + " ".join(
                f"{key.upper()}={'DOWN' if keys.get(key) else 'up'}"
                for key in ("up", "left", "right")
            ),
        )
        for row in rows:
            cv.putText(
                image,
                row,
                (panel_x, text_y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.39,
                (225, 228, 234),
                1,
                cv.LINE_AA,
            )
            text_y += 20

    @staticmethod
    def _threat_colour(threat: float) -> tuple[int, int, int]:
        """Green for negligible threat, shading to red as it approaches 1."""
        weight = min(1.0, max(0.0, threat))
        return (0, round(220 * (1.0 - weight)), round(60 + 175 * weight))

    @staticmethod
    def _dashed_rectangle(
        image: np.ndarray,
        top_left: tuple[int, int],
        bottom_right: tuple[int, int],
        colour: tuple[int, int, int],
        thickness: int = 2,
        dash: int = 6,
    ) -> None:
        """Dashed box for ghost threats (retained memory, not a detection)."""
        x0, y0 = top_left
        x1, y1 = bottom_right
        for x in range(x0, x1, dash * 2):
            cv.line(image, (x, y0), (min(x + dash, x1), y0), colour, thickness)
            cv.line(image, (x, y1), (min(x + dash, x1), y1), colour, thickness)
        for y in range(y0, y1, dash * 2):
            cv.line(image, (x0, y), (x0, min(y + dash, y1)), colour, thickness)
            cv.line(image, (x1, y), (x1, min(y + dash, y1)), colour, thickness)

    def _draw_gap_strip(
        self,
        image: np.ndarray,
        state: AvoidanceState,
        x: int,
        y: int,
        width: int,
    ) -> int:
        return draw_gap_strip(
            image,
            gaps=getattr(state, "gaps", ()),
            target_bearing=getattr(state, "target_bearing", 0.0),
            hold_turn=getattr(state, "hold_turn", False),
            x=x,
            y=y,
            width=width,
        )

    def _draw_cog_debug(
        self,
        image: np.ndarray,
        *,
        frame: np.ndarray | None,
        state: AvoidanceState | None,
        inference_ms: float | None,
        mode: str,
    ) -> None:
        panel_left = self.graph_width + self.coordinate_width
        panel_x = panel_left + 14
        cv.line(
            image,
            (panel_left, 38),
            (panel_left, self.height),
            (80, 84, 94),
            1,
        )
        cv.putText(
            image,
            "COG DETECTOR",
            (panel_x, 61),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 238, 242),
            1,
            cv.LINE_AA,
        )
        if frame is None or state is None:
            message = (
                "Cog detection is off."
                if mode == "OFF"
                else "Waiting for detections..."
            )
            cv.putText(
                image,
                message,
                (panel_x, 91),
                cv.FONT_HERSHEY_SIMPLEX,
                0.42,
                (130, 140, 155),
                1,
                cv.LINE_AA,
            )
            return

        available_width = self.width - panel_left - 28
        # Leave room below the thumbnail for the gap strip + four status rows.
        available_height = self.height - 72 - 132
        scale = min(
            available_width / frame.shape[1], available_height / frame.shape[0]
        )
        thumb_width = max(1, round(frame.shape[1] * scale))
        thumb_height = max(1, round(frame.shape[0] * scale))
        thumb = cv.resize(
            frame, (thumb_width, thumb_height), interpolation=cv.INTER_AREA
        )
        for item in state.threats:
            x0, y0, x1, y1 = (round(value * scale) for value in item.box)
            if item.blocking:
                colour = (0, 0, 255)
                label = f"DANGER {item.threat:.2f}"
            else:
                colour = self._threat_colour(item.threat)
                label = f"{item.threat:.2f}"
            if getattr(item, "ghost", False):
                # Ghost threats (retained memory of a vanished detection):
                # dimmed, dashed, and labelled so they read as assumptions.
                colour = tuple(channel // 2 for channel in colour)
                label = f"GHOST {label}"
                self._dashed_rectangle(thumb, (x0, y0), (x1, y1), colour, 2)
            else:
                cv.rectangle(thumb, (x0, y0), (x1, y1), colour, 3)
            cv.putText(
                thumb,
                label,
                (x0, max(11, y0 - 3)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.42,
                colour,
                1,
                cv.LINE_AA,
            )

        if state.blocked:
            cv.putText(
                thumb,
                "FORWARD BLOCKED",
                (thumb_width // 2 - 105, 26),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv.LINE_AA,
            )
        if state.engaged and state.heading_bias != 0.0:
            # Positive bias steers left; arrow shows the commanded escape
            # direction, length saturating at a 45-degree bias (the gap
            # planner's bias is unclamped, so cap the display only).
            arrow_y = thumb_height - 22
            center_x = thumb_width // 2
            extent = round((thumb_width // 3) * min(1.0, abs(state.heading_bias) / 45.0))
            tip_x = center_x - extent if state.heading_bias > 0 else center_x + extent
            cv.arrowedLine(
                thumb,
                (center_x, arrow_y),
                (tip_x, arrow_y),
                (0, 165, 255),
                3,
                cv.LINE_AA,
                tipLength=0.3,
            )
            side = "LEFT" if state.heading_bias > 0 else "RIGHT"
            cv.putText(
                thumb,
                f"steer {side} {abs(state.heading_bias):.0f} deg",
                (center_x - 70, arrow_y - 10),
                cv.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                1,
                cv.LINE_AA,
            )
        py = 72
        image[py : py + thumb_height, panel_x : panel_x + thumb_width] = thumb

        strip_height = self._draw_gap_strip(
            image, state, panel_x, py + thumb_height + 6, thumb_width
        )
        text_y = py + thumb_height + strip_height + 21
        if state.blocked:
            forward_text = "BLOCKED"
        elif state.engaged:
            forward_text = "biased"
        else:
            forward_text = "clear"
        rows = (
            f"mode: {mode}   yolo: "
            + (f"{inference_ms:.1f} ms" if inference_ms is not None else "—"),
            f"tags: {len(state.threats)}   threat: {state.total_threat:.2f}",
            f"bias: {state.heading_bias:+.1f} deg   raw: {state.raw_bias:+.1f} deg",
            f"forward: {forward_text}   avoiding: "
            + ("YES" if state.engaged else "no"),
        )
        for row in rows:
            cv.putText(
                image,
                row,
                (panel_x, text_y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.39,
                (225, 228, 234),
                1,
                cv.LINE_AA,
            )
            text_y += 20

    def render(
        self,
        *,
        route: Route | None = None,
        position: Point | None = None,
        game_heading: float | None = None,
        command: ControlCommand | None = None,
        status: str = "WAITING FOR COORDINATES",
        coordinate_frame: np.ndarray | None = None,
        coordinate_result: DetectionResult | None = None,
        raw_coordinate: dict[str, float] | None = None,
        smoothed_coordinate: dict[str, float] | None = None,
        key_state: dict[str, bool] | None = None,
        loop_ms: float | None = None,
        cog_frame: np.ndarray | None = None,
        cog_state: AvoidanceState | None = None,
        cog_inference_ms: float | None = None,
        cog_mode: str = "OFF",
    ) -> np.ndarray:
        image = self._base.copy()
        if route is not None:
            self._draw_route_areas(
                image,
                route,
                command.segment_index if command is not None else None,
            )
            transformed = [self.viewport.transform(point) for point in route.points]
            for index, (start, end) in enumerate(zip(transformed, transformed[1:])):
                active = command is not None and index == command.segment_index
                cv.line(
                    image,
                    start,
                    end,
                    (20, 220, 255) if active else (40, 190, 80),
                    5 if active else 3,
                    cv.LINE_AA,
                )
            cv.circle(image, transformed[0], 7, (255, 190, 30), -1, cv.LINE_AA)
            cv.circle(image, transformed[-1], 9, (40, 40, 245), 2, cv.LINE_AA)

        if command is not None:
            lookahead = self.viewport.transform(command.lookahead_point)
            cv.circle(image, lookahead, 7, (0, 165, 255), 2, cv.LINE_AA)
            if position is not None:
                cv.line(
                    image,
                    self.viewport.transform(position),
                    lookahead,
                    (0, 120, 180),
                    1,
                    cv.LINE_AA,
                )

        if position is not None:
            center = self.viewport.transform(position)
            cv.circle(image, center, 7, (255, 110, 50), -1, cv.LINE_AA)
            if game_heading is not None:
                angle = radians(game_heading_to_math(game_heading))
                tip = (
                    round(center[0] + 24 * cos(angle)),
                    round(center[1] - 24 * sin(angle)),
                )
                cv.arrowedLine(
                    image,
                    center,
                    tip,
                    (255, 210, 80),
                    3,
                    cv.LINE_AA,
                    tipLength=0.35,
                )

        cv.rectangle(image, (0, 0), (self.width, 38), (15, 17, 21), -1)
        detail = status
        if command is not None:
            detail += (
                f" | remaining {command.distance_to_target:.1f}"
                f" | turn {command.heading_error:+.1f} deg"
            )
        cv.putText(
            image,
            detail,
            (14, 25),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 238, 242),
            1,
            cv.LINE_AA,
        )
        self._draw_coordinate_debug(
            image,
            frame=coordinate_frame,
            result=coordinate_result,
            raw_coordinate=raw_coordinate,
            smoothed_coordinate=smoothed_coordinate,
            key_state=key_state,
            loop_ms=loop_ms,
        )
        self._draw_cog_debug(
            image,
            frame=cog_frame,
            state=cog_state,
            inference_ms=cog_inference_ms,
            mode=cog_mode,
        )
        return image
