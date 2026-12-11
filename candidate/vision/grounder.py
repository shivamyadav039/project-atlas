"""
Pluggable asynchronous plain-English VisionGrounder for Level 3.

Supports:
  - Live VLM/LLM APIs via env vars: VISION_API_URL, VISION_API_KEY, VISION_MODEL
    (both OpenAI-compatible Chat Completions and Gemini REST generateContent).
  - Offline / mock mode for deterministic testing and zero-key benchmarking.
  - Non-blocking background worker thread so the >= 15 FPS tracking loop never stalls.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


GROUNDING_SYSTEM_PROMPT = (
    "You are a precise visual grounding engine. Given an image and a plain-English "
    "object description, locate the single best matching object. "
    "Respond ONLY with valid JSON (no markdown fences) matching:\n"
    '{"found": true|false, "bbox_norm": [x, y, w, h], "center_norm": [cx, cy], '
    '"color_hint": "red|blue|green|yellow|orange|white|black|silver|other", '
    '"confidence": 0.0-1.0, "reason": "short note"}\n'
    "All coordinates must be normalized in [0.0, 1.0] where (x, y) is top-left."
)

COLOR_HSV_RANGES: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "red": [((0, 90, 60), (10, 255, 255)), ((170, 90, 60), (180, 255, 255))],
    "orange": [((10, 100, 70), (24, 255, 255))],
    "yellow": [((22, 90, 70), (36, 255, 255))],
    "green": [((36, 60, 50), (85, 255, 255))],
    "cyan": [((85, 70, 60), (102, 255, 255))],
    "blue": [((98, 70, 50), (132, 255, 255))],
    "purple": [((130, 60, 50), (165, 255, 255))],
    "white": [((0, 0, 195), (180, 45, 255))],
    "silver": [((0, 0, 140), (180, 45, 235))],
    "black": [((0, 0, 0), (180, 255, 55))],
}


def load_dotenv_if_present(dotenv_path: Optional[str] = None) -> None:
    """Minimal .env loader (does not override existing environment variables)."""
    candidates = [dotenv_path] if dotenv_path else [
        os.path.join(os.path.dirname(__file__), ".env"),
        os.path.join(os.getcwd(), ".env"),
    ]
    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                val = v.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val


@dataclass
class GroundingResult:
    found: bool
    bbox_norm: Optional[Tuple[float, float, float, float]] = None
    center_norm: Optional[Tuple[float, float]] = None
    color_hint: Optional[str] = None
    confidence: float = 0.0
    timestamp_ms: float = 0.0
    source: str = "offline"
    reason: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)


def _extract_json_object(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _parse_prompt_hints(description: str) -> Tuple[Optional[str], Optional[str]]:
    text = description.lower()
    color_hint = None
    for cname in COLOR_HSV_RANGES:
        if re.search(rf"\b{re.escape(cname)}\b", text):
            color_hint = cname
            break
    spatial_hint = None
    for s in ("left", "right", "top", "bottom", "center"):
        if re.search(rf"\b{s}\b", text):
            spatial_hint = s
            break
    return color_hint, spatial_hint


class VisionGrounder:
    """Pluggable VLM/LLM grounder supporting live REST APIs and offline/mock mode."""

    def __init__(
        self,
        mode: str = "auto",
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        mock_response: Optional[Dict[str, Any]] = None,
        timeout_s: float = 12.0,
    ) -> None:
        load_dotenv_if_present()
        self.api_url = api_url or os.environ.get("VISION_API_URL", "").strip()
        self.api_key = api_key or os.environ.get("VISION_API_KEY", "").strip()
        self.model = model or os.environ.get("VISION_MODEL", "gpt-4o-mini").strip()
        self.timeout_s = timeout_s
        self.mock_response = mock_response

        if mode == "auto":
            self.mode = "live" if (self.api_url and self.api_key) else "offline"
        else:
            self.mode = mode

    def ground(self, frame_bgr: np.ndarray, description: str, timestamp_ms: float) -> GroundingResult:
        if self.mock_response is not None:
            return self._from_json(self.mock_response, timestamp_ms, source="mock-json")
        if self.mode == "live":
            if not self.api_key or not self.api_url:
                raise RuntimeError(
                    "Live VisionGrounder requires VISION_API_URL and VISION_API_KEY."
                )
            return self._ground_live_api(frame_bgr, description, timestamp_ms)
        return self._ground_offline_heuristic(frame_bgr, description, timestamp_ms)

    def _from_json(self, data: Dict[str, Any], timestamp_ms: float, source: str) -> GroundingResult:
        found = bool(data.get("found", False))
        bbox = data.get("bbox_norm")
        center = data.get("center_norm")
        bbox_t = (
            (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            if found and isinstance(bbox, (list, tuple)) and len(bbox) == 4
            else None
        )
        center_t = (
            (float(center[0]), float(center[1]))
            if found and isinstance(center, (list, tuple)) and len(center) == 2
            else (
                (bbox_t[0] + bbox_t[2] * 0.5, bbox_t[1] + bbox_t[3] * 0.5)
                if bbox_t is not None
                else None
            )
        )
        return GroundingResult(
            found=found and bbox_t is not None,
            bbox_norm=bbox_t,
            center_norm=center_t,
            color_hint=data.get("color_hint"),
            confidence=float(data.get("confidence", 0.9 if found else 0.0)),
            timestamp_ms=timestamp_ms,
            source=source,
            reason=str(data.get("reason", "")),
            raw=data,
        )

    def _ground_live_api(
        self, frame_bgr: np.ndarray, description: str, timestamp_ms: float
    ) -> GroundingResult:
        # Downscale snapshot for fast VLM upload
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 640.0 / max(w, h))
        snap = cv2.resize(frame_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else frame_bgr
        ok, buf = cv2.imencode(".jpg", snap, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("Failed to encode frame for VLM grounding.")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        user_prompt = f'Locate object matching description: "{description}". Return JSON only.'

        is_gemini = "generativelanguage.googleapis.com" in self.api_url or ":generateContent" in self.api_url
        if is_gemini:
            url = self.api_url
            if "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            payload = {
                "contents": [{
                    "parts": [
                        {"text": f"{GROUNDING_SYSTEM_PROMPT}\n\n{user_prompt}"},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }],
                "generationConfig": {"temperature": 0.0, "response_mime_type": "application/json"},
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = self.api_url
            payload = {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    },
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"VLM API HTTP {exc.code}: {err_body[:300]}") from exc

        if is_gemini:
            text = body["candidates"][0]["content"]["parts"][0]["text"]
        else:
            text = body["choices"][0]["message"]["content"]

        parsed = _extract_json_object(text)
        return self._from_json(parsed, timestamp_ms, source=f"live:{self.model}")

    def _ground_offline_heuristic(
        self, frame_bgr: np.ndarray, description: str, timestamp_ms: float
    ) -> GroundingResult:
        """
        Zero-key offline grounding using plain-English color + spatial hints.
        Enables full offline testing and FPS benchmarking without a paid API key.
        """
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        color_hint, spatial_hint = _parse_prompt_hints(description)

        if color_hint and color_hint in COLOR_HSV_RANGES:
            mask = np.zeros((h, w), dtype=np.uint8)
            for lo, hi in COLOR_HSV_RANGES[color_hint]:
                mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        else:
            # Fallback: most saturated / salient foreground region
            sat = hsv[:, :, 1]
            _, mask = cv2.threshold(sat, 85, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        min_area = max(60, int(0.0008 * h * w))
        best_idx = -1
        best_score = -1.0

        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            cx, cy = float(centroids[idx][0]) / w, float(centroids[idx][1]) / h
            spatial_weight = 1.0
            if spatial_hint == "left":
                spatial_weight = 1.5 - cx
            elif spatial_hint == "right":
                spatial_weight = 0.5 + cx
            elif spatial_hint == "top":
                spatial_weight = 1.5 - cy
            elif spatial_hint == "bottom":
                spatial_weight = 0.5 + cy
            elif spatial_hint == "center":
                spatial_weight = 1.5 - (abs(cx - 0.5) + abs(cy - 0.5))
            score = area * max(0.1, spatial_weight)
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx == -1:
            return GroundingResult(
                found=False,
                color_hint=color_hint,
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                source="offline-heuristic",
                reason="No matching region found.",
            )

        x = float(stats[best_idx, cv2.CC_STAT_LEFT]) / w
        y = float(stats[best_idx, cv2.CC_STAT_TOP]) / h
        bw = float(stats[best_idx, cv2.CC_STAT_WIDTH]) / w
        bh = float(stats[best_idx, cv2.CC_STAT_HEIGHT]) / h
        cx, cy = float(centroids[best_idx][0]) / w, float(centroids[best_idx][1]) / h
        return GroundingResult(
            found=True,
            bbox_norm=(x, y, bw, bh),
            center_norm=(cx, cy),
            color_hint=color_hint,
            confidence=0.88,
            timestamp_ms=timestamp_ms,
            source="offline-heuristic",
            reason=f"Offline match (color={color_hint}, spatial={spatial_hint})",
        )


class AsyncGrounderWorker:
    """Non-blocking background worker for VLM/LLM grounding."""

    def __init__(self, grounder: VisionGrounder) -> None:
        self.grounder = grounder
        self._lock = threading.Lock()
        self._busy = False
        self._latest_result: Optional[GroundingResult] = None
        self._last_error: Optional[str] = None
        self._consumed_seq = 0
        self._result_seq = 0

    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    def submit_if_idle(self, frame_bgr: np.ndarray, timestamp_ms: float, description: str) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._busy = True
        frame_copy = frame_bgr.copy()
        thread = threading.Thread(
            target=self._run_job,
            args=(frame_copy, timestamp_ms, description),
            daemon=True,
        )
        thread.start()
        return True

    def _run_job(self, frame_bgr: np.ndarray, timestamp_ms: float, description: str) -> None:
        try:
            res = self.grounder.ground(frame_bgr, description, timestamp_ms)
            with self._lock:
                self._latest_result = res
                self._result_seq += 1
                self._last_error = None
        except Exception as exc:  # pragma: no cover - network/API error path
            with self._lock:
                self._last_error = str(exc)
        finally:
            with self._lock:
                self._busy = False

    def poll_new_result(self) -> Optional[GroundingResult]:
        with self._lock:
            if self._result_seq > self._consumed_seq and self._latest_result is not None:
                self._consumed_seq = self._result_seq
                return self._latest_result
            return None

    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error
