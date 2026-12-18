import cv2
import numpy as np

cv2.setNumThreads(1)


def face_image(path, landmarks, size, flip):
    # OpenCV on Windows can misread non-ASCII paths passed to imread.
    if str(path).isascii():
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    else:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not decode {path}")
    h, w = image.shape[:2]
    lower, upper = landmarks.min(axis=0), landmarks.max(axis=0)
    middle = (lower + upper) / 2
    radius = max(upper - lower) * .72
    x0, y0 = np.maximum(np.floor(middle - radius), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(middle + radius), (w, h)).astype(int)
    if x1 > x0 + 2 and y1 > y0 + 2:
        image = image[y0:y1, x0:x1]
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    if flip:
        image = cv2.flip(image, 1)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
