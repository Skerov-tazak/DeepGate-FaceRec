import pathlib
from dataclasses import dataclass

import torch
from PIL import Image

from src.data import get_eval_transforms
from src.trainer import MetricTrainer


@dataclass
class SuccessMetrics:
    """Dataclass for the data (experiments and graphs later from it)."""

    tau: float
    tar: float
    far: float
    frr: float
    balanced_accuracy: float


class SmartGate:
    """Class that does smartgate stuff ()."""

    def __init__(self, trainer: MetricTrainer):
        """Initialises the class."""
        self.trainer = trainer
        self.authorised_tensor: torch.Tensor  # (A,d) tensor with all tensors
        self.names: list[str] = []  # translates (1, d) tensors to labels
        self.transform = get_eval_transforms((128, 128))

    def register_directory(self, batch_size: int, path: pathlib.Path | str) -> None:
        """Registers all images from the directory into authorised_tensor and names."""

        images: list[torch.Tensor] = []
        path = pathlib.Path(path)
        for file in path.iterdir():
            if file.is_file():
                raw_image = Image.open(file).convert("RGB")
                processed: torch.Tensor = self.transform(raw_image).unsqueeze(0)
                images.append(processed)
                self.names.append(file.name.split("0")[0])

        embedding_list: list[torch.Tensor] = []

        for current in range(0, len(images), batch_size):
            # Take real_batch images together
            batch = torch.cat(images[current : current + batch_size])

            # predict all at once
            embeddings = self.trainer.predict(batch)

            embedding_list.append(embeddings)
            # aggregate all into one big tensor

        self.authorised_tensor = torch.cat(embedding_list)

    def register_new_image(self, image_path: pathlib.Path | str) -> None:
        """Registers one new image."""
        image_path = pathlib.Path(image_path)
        image_tensor = self.image_path_to_tensor(image_path)
        embedding = self.trainer.predict(image_tensor)
        self.names.append(image_path.name.split("0")[0])
        self.authorised_tensor = torch.cat((self.authorised_tensor, embedding), dim=0)

    def image_path_to_tensor(self, path: pathlib.Path | str) -> torch.Tensor:
        """Returns a full (1,3,Size,Size) tensor."""

        path = pathlib.Path(path)
        if path.is_file():
            raw_image = Image.open(path).convert("RGB")
            processed: torch.Tensor = self.transform(raw_image).unsqueeze(0)
            return processed
        else:
            raise ValueError

    def calcuate_smallest_distance(self, embedding: torch.Tensor) -> torch.return_types.min:
        """Calculates the closest authorised image distance."""
        if embedding.shape[1] != self.authorised_tensor.shape[1]:
            raise ValueError

        distances = torch.sum(
            (self.authorised_tensor - embedding).square(), dim=1, keepdim=False
        )
        smallest = torch.min(distances, dim=0, keepdim=False)

        return smallest

    def get_closest_match(self, image_path: pathlib.Path | str) -> tuple[float, str]:
        """Calculates the closest matching vector and finds its label."""
        image_tensor = self.image_path_to_tensor(image_path)
        embedding = self.trainer.predict(image_tensor)
        smallest_dist = self.calcuate_smallest_distance(embedding)

        return (smallest_dist.values.item(), self.names[smallest_dist.indices])

    def check_access(self, image_path: pathlib.Path | str, tau: float) -> tuple[bool, str]:
        """Decides whether this person is authorised or not."""
        match = self.get_closest_match(image_path)

        if match[0] <= tau:
            return (True, match[1])
        else:
            return (False, "Unauthorised")

    def perform_sweep(
        self, impostor_dmin: list[float], authorised_dmin: list[float], taus: list[float]
    ) -> list[SuccessMetrics]:
        """Sweeps across Tau values and reports results."""
        result: list[SuccessMetrics] = []

        for tau in taus:
            total_authorised_accepted = sum([x <= tau for x in authorised_dmin])
            total_impostors_accepted = sum([x <= tau for x in impostor_dmin])
            tar = float(total_authorised_accepted) / float(len(authorised_dmin))
            far = float(total_impostors_accepted) / float(len(impostor_dmin))
            frr = float(1 - tar)
            balanced_accuracy = float(tar + 1 - far) / 2

            metrics = SuccessMetrics(
                tau=tau, tar=tar, far=far, frr=frr, balanced_accuracy=balanced_accuracy
            )

            result.append(metrics)

        return result
