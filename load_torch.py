import torch
from torch.utils.data import Dataset, DataLoader
import tensorflow_datasets as tfds
from PIL import Image
import random

class PCamTorchDataset(Dataset):
    def __init__(self, split="train", transform=None, max_samples=None, seed=42, balanced=True):
        self.ds = tfds.load("patch_camelyon", split=split, as_supervised=True)
        self.transform = transform
        self.data = list(self.ds)

        if max_samples:
            random.seed(seed)

            if balanced:
                # Separate by class
                class0 = [ex for ex in self.data if ex[1].numpy() == 0]
                class1 = [ex for ex in self.data if ex[1].numpy() == 1]

                # How many per class?
                per_class = max_samples // 2

                class0_sample = random.sample(class0, min(per_class, len(class0)))
                class1_sample = random.sample(class1, min(per_class, len(class1)))

                self.data = class0_sample + class1_sample
                random.shuffle(self.data)
            else:
                # Just random subset (not balanced)
                self.data = random.sample(self.data, min(max_samples, len(self.data)))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image, label = self.data[idx]
        image, label = image.numpy(), label.numpy()

        image = Image.fromarray(image)
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


def get_loader(split="train", batch_size=32, transform=None, max_samples=None, balanced=True):
    dataset = PCamTorchDataset(split=split, transform=transform, max_samples=max_samples, balanced=balanced)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
