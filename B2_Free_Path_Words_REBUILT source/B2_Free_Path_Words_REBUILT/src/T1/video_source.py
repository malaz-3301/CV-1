import re
import warnings
from pathlib import Path

import cv2


class VideoSource:
    SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    def __init__(self, source, source_type=None, camera_backend=cv2.CAP_ANY,
                 camera_size=(1280, 720), image_extensions=None):
        self.source_type = self._detect_source_type(source, source_type)
        self.source = source
        self._capture = None
        self._image_paths = []
        self._image_index = self._frames_read = 0
        self._current_image_path = None
        self._released = False

        if self.source_type == "images":
            self.source = Path(source).expanduser()
            if not self.source.is_dir():
                raise NotADirectoryError(self.source)
            extensions = self.SUPPORTED_IMAGE_EXTENSIONS if image_extensions is None else image_extensions
            extensions = {"." + ext.lower().lstrip(".") for ext in extensions}
            self._image_paths = sorted(
                (p for p in self.source.iterdir() if p.is_file() and p.suffix.lower() in extensions),
                key=self._natural_sort_key,
            )
            if not self._image_paths:
                raise ValueError(f"No supported images found in: {self.source}")
            return

        if self.source_type == "camera":
            if not isinstance(source, int) or isinstance(source, bool):
                raise TypeError("Camera source must be an integer index.")
            if source < 0:
                raise ValueError("Camera index cannot be negative.")
            if camera_size is not None and (len(camera_size) != 2 or min(camera_size) <= 0):
                raise ValueError("camera_size must contain positive width and height.")
            self._capture = cv2.VideoCapture(source, camera_backend)
        else:
            self.source = Path(source).expanduser()
            if not self.source.is_file():
                raise FileNotFoundError(self.source)
            self._capture = cv2.VideoCapture(str(self.source))

        try:
            if not self._capture.isOpened():
                raise RuntimeError(f"Could not open source: {self.source}")
            if self.source_type == "camera" and camera_size is not None:
                self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, camera_size[0])
                self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_size[1])
        except Exception:
            self.release()
            raise

    @staticmethod
    def _detect_source_type(source, source_type):
        if source_type is not None:
            kind = source_type.lower().strip()
            if kind not in {"camera", "video", "images"}:
                raise ValueError("source_type must be camera, video or images.")
            return kind
        if isinstance(source, int) and not isinstance(source, bool):
            return "camera"
        path = Path(source).expanduser()
        if path.is_dir():
            return "images"
        if path.is_file():
            return "video"
        raise FileNotFoundError(f"Could not identify source: {source}")

    @staticmethod
    def _natural_sort_key(path):
        return tuple(int(part) if part.isdigit() else part
                     for part in re.split(r"(\d+)", path.name.casefold()))

    def isOpened(self):
        if self._released:
            return False
        if self.source_type == "images":
            return bool(self._image_paths)
        return self._capture.isOpened()

    def read(self):
        if not self.isOpened():
            return False, None
        if self.source_type != "images":
            ok, frame = self._capture.read()
            if ok and frame is not None:
                self._frames_read += 1
                return True, frame
            return False, None

        while self._image_index < len(self._image_paths):
            path = self._image_paths[self._image_index]
            self._image_index += 1
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                warnings.warn(f"Could not read image: {path}", RuntimeWarning)
                continue
            self._frames_read += 1
            self._current_image_path = path
            return True, frame
        return False, None

    def release(self):
        if not self._released and self._capture is not None:
            self._capture.release()
        self._released = True

    @property
    def backend_name(self):
        return self._capture.getBackendName() if self._capture is not None and self.isOpened() else None

    @property
    def frames_read(self):
        return self._frames_read

    @property
    def total_images(self):
        return len(self._image_paths)

    @property
    def current_image_path(self):
        return self._current_image_path

    def __enter__(self):
        if not self.isOpened():
            raise RuntimeError("Video source is not open.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
