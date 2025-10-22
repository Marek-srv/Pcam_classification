import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from skimage.restoration import wiener


# ----------------------------
# 1. Noise Addition
# ----------------------------
def add_gaussian_noise(img, mean=0, var=0.01):
    """Add Gaussian noise to an image"""
    img_float = img.astype(np.float32) / 255.0
    noise = np.random.normal(mean, np.sqrt(var), img.shape)
    noisy = np.clip(img_float + noise, 0, 1)
    return np.uint8(noisy * 255)


def add_salt_pepper_noise(img, amount=0.05):
    """Add salt & pepper noise to an image"""
    noisy = img.copy()
    num_salt = np.ceil(amount * img.size * 0.5).astype(int)
    num_pepper = np.ceil(amount * img.size * 0.5).astype(int)

    # Salt
    coords = [np.random.randint(0, i - 1, num_salt) for i in img.shape]
    noisy[tuple(coords)] = 255

    # Pepper
    coords = [np.random.randint(0, i - 1, num_pepper) for i in img.shape]
    noisy[tuple(coords)] = 0

    return noisy


# ----------------------------
# 2. Denoising Filters
# ----------------------------
def gaussian_denoise(img, ksize=5, sigma=1):
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)

def median_denoise(img, ksize=5):
    return cv2.medianBlur(img, ksize)

def bilateral_denoise(img, d=9, sigma_color=75, sigma_space=75):
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


# ----------------------------
# 3. Deblurring
# ----------------------------
def inverse_filter(blurred, kernel):
    """Simple inverse filter for deblurring"""
    blurred = blurred.astype(np.float32) / 255.0
    kernel = kernel / np.sum(kernel)
    restored = convolve2d(blurred, kernel, mode='same')
    restored = np.clip(restored, 0, 1)
    return np.uint8(restored * 255)


def wiener_filter(blurred, kernel, K=0.01):
    """Wiener filter for deblurring"""
    blurred = blurred.astype(np.float32) / 255.0
    kernel = kernel / np.sum(kernel)
    restored = wiener(blurred, kernel, K)
    restored = np.clip(restored, 0, 1)
    return np.uint8(restored * 255)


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

    # --- Noise Demo ---
    gauss_noisy = add_gaussian_noise(img, 0, 0.01)
    sp_noisy = add_salt_pepper_noise(img, 0.05)

    show_images([img, gauss_noisy, sp_noisy], ["Original", "Gaussian Noise", "Salt & Pepper Noise"])

    # --- Denoising Demo ---
    gauss_denoised = gaussian_denoise(gauss_noisy)
    median_denoised = median_denoise(sp_noisy)
    bilateral_denoised = bilateral_denoise(gauss_noisy)

    show_images([gauss_noisy, gauss_denoised, bilateral_denoised], ["Gaussian Noisy", "Gaussian Denoised", "Bilateral"])
    show_images([sp_noisy, median_denoised], ["Salt & Pepper", "Median Denoised"])

    # --- Deblurring Demo ---
    # Simulate blur
    kernel = np.ones((5, 5)) / 25
    blurred = cv2.filter2D(img, -1, kernel)

    inv_restored = inverse_filter(blurred, kernel)
    wiener_restored = wiener_filter(blurred, kernel, K=0.01)

    show_images([img, blurred, inv_restored, wiener_restored],
                ["Original", "Blurred", "Inverse Restored", "Wiener Restored"])


if __name__ == "__main__":
    main()
