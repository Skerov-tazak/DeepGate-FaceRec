import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops.boxes import torchvision

from src import data, losses, mining
from src.metrics import VerificationMetrics, evaluate_verification, generate_evaluation_pairs
from src.models import FaceEmbeddingNet


@dataclass
class EpochStats:
    """Container for per-epoch training and validation metrics.

    Attributes:
                                                                                                                                    train_loss: Average triplet margin loss across processed training batches.
                                                                                                                                    active_triplets_ratio: Fraction in ``[0.0, 1.0]`` of mined triplets that violated
                                                                                                                                                                                                                                                                    the margin (``d(a, p) - d(a, n) + margin > 0``).
                                                                                                                                    val_accuracy: Best 1:1 verification accuracy on validation pairs.
                                                                                                                                    val_auc: ROC Area Under the Curve on validation pairs.
                                                                                                                                    val_eer: Equal Error Rate on validation pairs (lower is better).
                                                                                                                                    val_margin: Separation gap ``mean_neg_dist - mean_pos_dist`` on validation pairs.
                                                                                                                                    epoch: 1-based epoch index.
                                                                                                                                    is_best: ``True`` if this epoch achieved the best monitored validation score so far.
    """

    train_loss: float
    active_triplets_ratio: float
    val_accuracy: float
    val_auc: float
    val_eer: float
    val_margin: float
    epoch: int = 0
    is_best: bool = False


class MetricTrainer:
    """Trainer for the network."""

    def __init__(
        self,
        train_dataset: torchvision.datasets.ImageFolder,
        val_dataset: torch.utils.data.Dataset[tuple[torch.Tensor, int]],
        num_val_pairs: int = 10000,
        embedding_lr: float = 1e-3,
        backbone_lr: float = 1e-4,
        path: str | None = None,
        reduction: Literal["mean", "sum"] = "mean",
        classes_per_batch_p: int = 20,
        images_per_class_k: int = 4,
        margin: float = 0.2,
        fallback: Literal["hardest", "none"] = "hardest",
        mining_function: Literal["hard", "semi-hard", "random"] = "semi-hard",
        backbone: Literal["resnet18", "mobilenet_v3_small"] = "resnet18",
        embedding_dim: int = 128,
        pretrained: bool = True,
        batches_per_epoch: int | None = None,
        seed: int | None = None,
        freeze_backbone: bool = False,
    ):
        """Initialises the trainer."""
        # Seed all randomness

        def seed_everything(seed: int = 42) -> None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        if seed is not None:
            self.seed = seed
            seed_everything(seed)
        else:
            self.seed = 42
            seed_everything()

        self.path = path
        self.mining_function = mining_function
        self.fallback: Literal["hardest", "none"] = fallback
        self.margin = margin
        self.backbone = backbone
        self.reduction = reduction
        self.classes_per_batch_p = classes_per_batch_p
        self.images_per_class_k = images_per_class_k
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.num_val_pairs = num_val_pairs

        # Register the model and the dataloader
        self.model = FaceEmbeddingNet(backbone, embedding_dim, pretrained, freeze_backbone)
        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_sampler=data.PKBatchSampler(
                data.build_identity_index_map(self.train_dataset),  # type: ignore[no-untyped-call]
                classes_per_batch_p,
                images_per_class_k,
                batches_per_epoch,
                seed=seed,
            ),
        )
        self.val_dataloader = DataLoader(self.val_dataset, batch_size=128, shuffle=False)

        # select device
        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        print(f"Using device: {self.device}")

        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": self.model.backbone.parameters(), "lr": backbone_lr},
                {"params": self.model.projection_head.parameters(), "lr": embedding_lr},
            ]
        )

        self.loss = losses.TripletMarginLoss(margin, "none")

        pass

    def fit(self, epochs: int) -> list[EpochStats]:
        """Function performing the training.

        Arguments:
                                                                                                                                        epochs: epoch count
        Returns:
                                                                                                                                        list[EpochStats] with info for each batch
        """

        epoch_stats: list[EpochStats] = []
        best_accuracy: float = 0.0

        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss: float = 0
            total_active_triples: int = 0
            total_triples: int = 0
            batches: int = 0

            for images, labels in self.train_dataloader:
                batches += 1
                images = images.to(self.device)
                labels = labels.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)  # Reset gradients

                embeddings = self.model(images)

                if self.mining_function == "semi-hard":
                    a, p, n = mining.mine_semi_hard_triplets(
                        embeddings, labels, self.margin, self.fallback
                    )
                elif self.mining_function == "hard":
                    a, p, n = mining.mine_batch_hard_triplets(embeddings, labels)
                    # What percentage of vectors actually became anchors (had valid triplet)?
                elif self.mining_function == "random":
                    a, p, n = mining.mine_random_triplets(embeddings, labels)
                else:
                    raise ValueError

                loss = self.loss(a, p, n)

                if self.reduction == "mean":
                    if loss.shape[0] == 0:
                        red_loss = torch.sum(loss, dim=0)  # fallback
                    else:
                        red_loss = torch.mean(loss, dim=0)
                elif self.reduction == "sum":
                    red_loss = torch.sum(loss, dim=0)
                else:
                    raise ValueError

                total_loss += red_loss.item()
                total_active_triples += (loss > 0).sum().item()
                total_triples += torch.numel(loss)

                red_loss.backward()  # type: ignore[no-untyped-call]
                self.optimizer.step()

            # eval phase
            metrics: VerificationMetrics = self.validate()

            if best_accuracy < metrics.best_accuracy:
                is_best = True
                best_accuracy = metrics.best_accuracy
                if self.path is not None:
                    torch.save(self.model.state_dict(), self.path)
            else:
                is_best = False

            if total_triples != 0:
                atr = float(total_active_triples) / float(total_triples)
            else:
                atr = 0

            stats: EpochStats = EpochStats(
                val_auc=metrics.auc,
                val_eer=metrics.eer,
                val_accuracy=metrics.best_accuracy,
                val_margin=metrics.mean_neg_dist - metrics.mean_pos_dist,
                epoch=epoch,
                train_loss=total_loss / batches,
                active_triplets_ratio=atr,
                is_best=is_best,
            )

            epoch_stats.append(stats)

        return epoch_stats

    def embed(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns validation set labels and embeddings"""

        self.model.eval()
        with torch.no_grad():
            full_labels = []
            full_embeddigns = []

            for images, labels in self.val_dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                embeddings = self.model(images)

                full_labels.append(labels)
                full_embeddigns.append(embeddings)

            tensor_embeddings = torch.cat(full_embeddigns)
            tensor_labels = torch.cat(full_labels)

            return (tensor_labels, tensor_embeddings)

    def validate(self) -> VerificationMetrics:
        """Perfomrs validaiton using generate_evaluation_pairs"""
        self.model.eval()
        with torch.no_grad():
            tensor_labels, tensor_embeddings = self.embed()

            distances, actual_matches = generate_evaluation_pairs(
                tensor_embeddings, tensor_labels, self.num_val_pairs, seed=self.seed
            )

            metrics: VerificationMetrics = evaluate_verification(distances, actual_matches)

            return metrics

    def predict(self, x: torch.Tensor):
        """Returns an embedding for any (3,W,H) tensor"""
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            return self.model(x)
