"""Vision processing module."""

from dataclasses import dataclass
from math import atan2, cos, sin

import cv2
import numpy as np

# ---------------------------
# Type and Object definitions
# ---------------------------

type Angle = float
type Image = np.ndarray


@dataclass
class Point2D:
    """Pixel coordinates from the top left, with x right and y down."""

    x: float
    y: float


@dataclass
class Object2D:
    """Object 2d position in a frame defined as a quadrilatere."""
    a: Point2D
    b: Point2D
    c: Point2D
    d: Point2D


@dataclass
class RobotPose:
    """Position in camera pixels and heading in radians.

    Zero points right. Positive angles turn toward the top of the image.
    """

    position: Point2D
    orientation: Angle


@dataclass
class VisionResult:
    """Thymio pose, obstacles, and target for one successfully captured frame."""

    thymio: RobotPose | None
    obstacles: list[Object2D]
    target: Object2D | None


# ---------------------------
# Main Vision module
# ---------------------------

class Vision:
    """Vision processing object specific to a camera."""

    def __init__(self, camera_id: int, *, robot_marker_id: int = 5, marker_dictionary: int = cv2.aruco.DICT_4X4_100,
    ) -> None:
        """Configure the camera and the marker mounted with its top toward the nose."""
        dictionary = cv2.aruco.getPredefinedDictionary(marker_dictionary)
        self.detector = cv2.aruco.ArucoDetector(dictionary)
        self.robot_marker_id = robot_marker_id
        self.cap = cv2.VideoCapture(camera_id)

    def step(self, *, render: bool = False) -> VisionResult | None:
        """Process one frame, returning None if the camera read fails."""
        raw = self.capture_frame()
        if raw is None:
            return None

        processed = self.process_frame(raw)
        thymio = self.find_thymio(processed)
        result = VisionResult(
            thymio=thymio,
            obstacles=self.find_obstacles(),
            target=self.find_target(),
        )
        if render:
            self.render_frame(raw, processed, thymio)
        return result

    def capture_frame(self) -> Image | None:
        """Read the next BGR image from the camera."""
        success, frame = self.cap.read()
        if not success or frame is None or frame.size == 0:
            return None
        return frame

    def render_frame(self, raw: Image, processed: Image, thymio: RobotPose | None) -> None:
        """Show the original feed and the grayscale frame with a pose overlay."""
        overlay = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        if thymio is None:
            status = "Thymio not detected"
        else:
            x, y = thymio.position.x, thymio.position.y
            heading = thymio.orientation
            center = (round(x), round(y))
            arrow_length = 40
            tip = (
                round(x + arrow_length * cos(heading)),
                round(y - arrow_length * sin(heading)),
            )
            color = (0, 255, 0)
            cv2.circle(overlay, center, 4, color, cv2.FILLED, cv2.LINE_AA)
            cv2.arrowedLine(overlay, center, tip, color, 2, cv2.LINE_AA)
            status = f"Thymio ({x:.1f}, {y:.1f}) px | {heading:+.2f} rad"

        for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(
                overlay, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                color, thickness, cv2.LINE_AA,
            )
        cv2.imshow("Vision: raw", raw)
        cv2.imshow("Vision: processed", overlay)
        cv2.waitKey(1)

    def process_frame(self, image: Image) -> Image:
        """Convert a camera frame to grayscale for marker detection."""
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def find_obstacles(self) -> list[Object2D]:
        """Placeholder for obstacle detection."""
        return []

    def find_target(self) -> Object2D | None:
        """Placeholder for target detection."""
        return None

    def find_thymio(self, image: Image) -> RobotPose | None:
        """Return the pose of the configured robot marker in the given frame."""
        corners, ids, _ = self.detector.detectMarkers(image)
        if ids is None:
            return None

        matches = np.flatnonzero(ids == self.robot_marker_id)
        if matches.size == 0:
            return None

        marker = corners[matches[0]].reshape(4, 2)
        center = marker.mean(axis=0)
        # OpenCV lists the marker's canonical top-left and top-right corners first.
        front = marker[:2].mean(axis=0)
        dx, dy = front - center
        
        return RobotPose(
            position=Point2D(x=float(center[0]), y=float(center[1])),
            orientation=atan2(-dy, dx),
        )
