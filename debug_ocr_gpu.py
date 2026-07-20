"""Debug script: run PaddleOCR on test.png using the GPU."""
import cv2 as cv
from paddleocr import PaddleOCR

IMAGE_PATH = "test.png"

image = cv.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(f"Could not load {IMAGE_PATH}")

ocr = PaddleOCR(
    use_textline_orientation=True,
    use_doc_unwarping=False,
    lang='en',
    device='gpu',
)

result = ocr.predict(image)

for res in result:
    res.print()
    res.save_to_img("debug_ocr_output")
    res.save_to_json("debug_ocr_output")
