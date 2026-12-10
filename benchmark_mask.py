
import time
import cv2
import numpy as np
from PIL import Image

image_path = "data/idrid/images/IDRiD_366.jpg"

img = np.array(Image.open(image_path).convert("RGB"))

h, w = img.shape[:2]
min_dim = min(h, w)
center = (w // 2, h // 2)

mask = np.zeros((h, w), dtype=np.uint8)
cv2.circle(mask, center, min_dim // 2, 1, -1)

# Original implementation
def original_mask(image):
    result = image.copy()
    result[mask == 0] = 0
    return result

# Proposed implementation
def optimized_mask(image):
    return cv2.bitwise_and(image, image, mask=mask)

# Warm-up
for _ in range(3):
    original_mask(img)
    optimized_mask(img)

# Benchmark
runs = 10
original_times = []
optimized_times = []

for _ in range(runs):
    start = time.perf_counter()
    original = original_mask(img)
    original_times.append((time.perf_counter() - start) * 1000)

    start = time.perf_counter()
    optimized = optimized_mask(img)
    optimized_times.append((time.perf_counter() - start) * 1000)

# Verify equivalence
print("Pixel-for-pixel identical:",
      np.array_equal(original, optimized))

print(f"Original mean: {np.mean(original_times):.2f} ms")
print(f"Optimized mean: {np.mean(optimized_times):.2f} ms")
