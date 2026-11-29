import cv2 as cv
from cv2.typing import MatLike
import numpy as np
import os 

path = os.path.dirname(os.path.abspath(__file__))
img = cv.imread(os.path.join(path, "images", "highway.jpeg"))

if img is None:
    raise FileNotFoundError(f'Could not read image: {os.path.join(path, "images", "highway.jpeg")}')

def apply_morphology_operations(binary_image: MatLike, kernel_size: int = 3, opt: int = cv.MORPH_OPEN) -> MatLike:
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (kernel_size, kernel_size))

    return cv.morphologyEx(binary_image, opt, kernel)

gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
blur = cv.GaussianBlur(gray, (5, 5), 0)
_, binary = cv.threshold(blur, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))

eroded  = cv.erode(binary, kernel, iterations=1)
dilated = cv.dilate(binary, kernel, iterations=1)

opened_3  = apply_morphology_operations(binary, kernel_size=3, opt=cv.MORPH_OPEN)
closed_3  = apply_morphology_operations(binary, kernel_size=3, opt=cv.MORPH_CLOSE)

opened_5  = apply_morphology_operations(binary, kernel_size=5, opt=cv.MORPH_OPEN)
closed_5  = apply_morphology_operations(binary, kernel_size=5, opt=cv.MORPH_CLOSE)

opened_9  = apply_morphology_operations(binary, kernel_size=9, opt=cv.MORPH_OPEN)
closed_9  = apply_morphology_operations(binary, kernel_size=9, opt=cv.MORPH_CLOSE)

# cv.imshow("binary", binary)
# cv.imshow("eroded", eroded)
# cv.imshow("dilated", dilated)
print("Opened 3 area: ", cv.countNonZero(opened_3))
print("Closed 3 area: ", cv.countNonZero(closed_3))
print("Opened 5 area: ", cv.countNonZero(opened_5))
print("Closed 5 area: ", cv.countNonZero(closed_5))
print("Opened 9 area: ", cv.countNonZero(opened_9))
print("Closed 9 area: ", cv.countNonZero(closed_9))
cv.imshow("opened 3 (noise removed)", opened_3)
cv.imshow("closed 3 (gaps filled)", closed_3)
cv.imshow("opened 5 (noise removed)", opened_5)
cv.imshow("closed 5 (gaps filled)", closed_5)
cv.imshow("opened 9 (noise removed)", opened_9)
cv.imshow("closed 9 (gaps filled)", closed_9)
cv.waitKey(0)
cv.destroyAllWindows()