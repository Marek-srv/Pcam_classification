import tensorflow_datasets as tfds

def download_pcam():
    """
    Downloads PatchCamelyon (PCam) dataset using TensorFlow Datasets.
    Returns train, validation, and test splits.
    """
    (ds_train, ds_val, ds_test), ds_info = tfds.load(
        "patch_camelyon",
        split=["train", "validation", "test"],
        shuffle_files=True,
        as_supervised=True,  # returns (image, label)
        with_info=True
    )
    return ds_train, ds_val, ds_test, ds_info

if __name__ == "__main__":
    ds_train, ds_val, ds_test, ds_info = download_pcam()
    print(ds_info)