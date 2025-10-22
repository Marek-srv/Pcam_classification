import tensorflow_datasets as tfds
import numpy as np
import cv2
import os
import random

# Load PCam dataset (train split only for speed)
ds = tfds.load("patch_camelyon", split="train", as_supervised=True)

def save_random_pcam_images(output_dir="photo", n=10):
    os.makedirs(output_dir, exist_ok=True)

    # Convert TF dataset to list of (image, label)
    data = list(tfds.as_numpy(ds))

    # Pick n random samples
    samples = random.sample(data, n)

    for i, (img, label) in enumerate(samples):
        # PCam images are 96x96 RGB
        filename = f"pcam_{i}_label{label}.png"
        path = os.path.join(output_dir, filename)

        # Save as PNG
        cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"✅ Saved {path}")

save_random_pcam_images("photo", 10)
