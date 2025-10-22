import cv2
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# 1. Scaling
# ----------------------------
def scale_image(img, fx=0.5, fy=0.5):
    return cv2.resize(img, None, fx=fx, fy=fy, interpolation=cv2.INTER_LINEAR)


# ----------------------------
# 2. Translation
# ----------------------------
def translate_image(img, tx=50, ty=50):
    rows, cols = img.shape[:2]
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, M, (cols, rows))


# ----------------------------
# 3. Rotation
# ----------------------------
def rotate_image(img, angle=45, scale=1.0):
    rows, cols = img.shape[:2]
    M = cv2.getRotationMatrix2D((cols // 2, rows // 2), angle, scale)
    return cv2.warpAffine(img, M, (cols, rows))


# ----------------------------
# 4. Affine Transformation
# ----------------------------
def affine_transform(img):
    rows, cols = img.shape[:2]
    pts1 = np.float32([[50, 50], [200, 50], [50, 200]])
    pts2 = np.float32([[10, 100], [200, 50], [100, 250]])
    M = cv2.getAffineTransform(pts1, pts2)
    return cv2.warpAffine(img, M, (cols, rows))


# ----------------------------
# 5. Perspective Transformation
# ----------------------------
def perspective_transform(img):
    rows, cols = img.shape[:2]
    pts1 = np.float32([[50, 50], [200, 50], [50, 200], [200, 200]])
    pts2 = np.float32([[10, 100], [200, 50], [100, 250], [220, 220]])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    return cv2.warpPerspective(img, M, (cols, rows))


# ----------------------------
# Helper: Show Images
# ----------------------------
def show_images(images, titles, cmap="gray"):
    n = len(images)
    plt.figure(figsize=(15, 5))
    for i in range(n):
        plt.subplot(1, n, i + 1)
        plt.imshow(images[i], cmap=cmap)
        plt.title(titles[i])
        plt.axis("off")
    plt.show()


# ----------------------------
# Demo Runner
# ----------------------------
def main():
    # Load grayscale image
    img = cv2.imread("/Users/sriramvishals/Ipsa_project/photo/pcam_0_label1.png", cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("❌ sample image not found at sample_images")

    # Geometric Transformations
    scaled = scale_image(img, 0.5, 0.5)
    translated = translate_image(img, 50, 50)
    rotated = rotate_image(img, 45)
    affine = affine_transform(img)
    perspective = perspective_transform(img)

    # Display results
    show_images([img, scaled, translated], ["Original", "Scaled", "Translated"])
    show_images([rotated, affine, perspective], ["Rotated", "Affine", "Perspective"])


if __name__ == "__main__":
    main()
