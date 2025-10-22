import matplotlib.pyplot as plt
import tensorflow_datasets as tfds

def preview_samples():
    ds_train = tfds.load("patch_camelyon", split="train", as_supervised=True)
    for i, (img, lbl) in enumerate(ds_train.take(5)):
        plt.imshow(img.numpy())
        plt.title(f"Label: {lbl.numpy()}")
        plt.show()

if __name__ == "__main__":
    preview_samples()