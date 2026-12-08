from typing import Literal

from torch.nn import TripletMarginLoss
from torch.utils.data import DataLoader
import numpy as np 
import random
from src import losses
from src import mining
from src.metrics import VerificationMetrics, evaluate_verification, generate_evaluation_pairs
from src.models import FaceEmbeddingNet
from src import data
import torch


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

	def __init__(self, 
		train_dataset,
		val_dataset,
		lr = 0.2,
		reduction: Literal["mean", "sum"] = "mean", 
		classes_per_batch_p: int = 20,
		images_per_class_k: int = 4,
		image_size: tuple[int, int] = (128, 128),
		margin: float = 0.2,
		fallback: Literal["hardest", "none"] = "hardest",
		mining_function: Literal["hard", "semi-hard", "random"] = "semi-hard",
		backbone: Literal["resnet18", "mobilenet_v3_small"] = "resnet18",
		embedding_dim: int = 128,
		pretrained: bool = True,
		batches_per_epoch: int | None = None,
		seed: int | None = None,
		freeze_backbone: bool = False
	):
		"""Initialises the trainer."""

		self.train_transforms = data.get_train_transforms(image_size)
		self.eval_transforms = data.get_eval_transforms(image_size)
		self.mining_function = mining_function
		self.fallback : Literal["hardest", "none"] = fallback
		self.margin = margin
		self.backbone = backbone
		self.reduction = reduction
		self.classes_per_batch_p = classes_per_batch_p
		self.images_per_class_k = images_per_class_k

		# Transform the datasets
		self.train_dataset = self.train_transforms(train_dataset)
		self.val_dataset = self.eval_transforms(val_dataset)

		# Register the model and the dataloader
		self.model = FaceEmbeddingNet(backbone, embedding_dim, pretrained, freeze_backbone) 
		self.train_dataloader = DataLoader(self.train_dataset, batch_sampler=data.PKBatchSampler(
			data.build_identity_index_map(self.train_dataset), 
			classes_per_batch_p, 
			images_per_class_k,
			batches_per_epoch
		))
		self.val_dataloader = DataLoader(self.val_dataset, batch_size=128,shuffle=False)


		# Seed all randomness

		def seed_everything(seed: int = 42) -> None:
			random.seed(seed)
			np.random.seed(seed)
			torch.manual_seed(seed)
			if torch.cuda.is_available():
				torch.cuda.manual_seed_all(seed)

		if seed != None:
			self.seed = seed
			seed_everything(seed)
		else:
			self.seed = 42 
			seed_everything()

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
		self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
		self.loss = losses.TripletMarginLoss(margin, 'none')


		pass

	def fit(self,
			epochs: int
			) -> list[EpochStats]:
		"""Function performing the training.
		Arguments:
			epochs: epoch count
		Returns:
			list[EpochStats] with info for each batch
		"""
		
		epoch_stats: list[EpochStats] = []
		best_accuracy = 0

		for epoch in range(epochs):

			stats: EpochStats = EpochStats()
			stats.epoch = epoch

			self.model.train()

			for images, labels in self.train_dataloader:

				images.to(self.device)
				self.optimizer.zero_grad(set_to_none=True) # Reset gradients
				
				# The embeddings are the same order as batch - (B, 128)
				# Because batch is P * K, then every K embeddings the class changes
				# So lalels is [0...0, 1...1, 2...2, ... P...P] within each K times.

				embeddings = self.model(images)

				if self.mining_function == "semi-hard":
					a, p, n = mining.mine_semi_hard_triplets(
							embeddings, 
							labels, 
							self.margin, 
							self.fallback)
					stats.active_triplets_ratio = 1.0
				elif self.mining_function == "hard":
					a, p, n = mining.mine_batch_hard_triplets(
							embeddings,
							labels)
					# What percentage of vectors actually became anchors (had valid triplet)?
					stats.active_triplets_ratio = float(a.shape[0]) / float(embeddings.shape[0]) 
				elif self.mining_function == "random":
					stats.active_triplets_ratio = 1.0
					a, p, n = mining.mine_random_triplets(
							embeddings, 
							labels) 
				else:
					raise ValueError

				
				loss = self.loss(a, p, n)
				
				stats.train_loss = loss 

				if self.reduction == "mean":
					if loss.shape[0] == 0:
						red_loss = torch.sum(loss, dim=0)  # fallback
					else:
						red_loss = torch.mean(loss, dim=0)
				elif self.reduction == "sum":
					red_loss = torch.sum(loss, dim=0)
				else:
					raise ValueError

				red_loss.backward()
				self.optimizer.step()

			# eval phase
			self.model.eval()
			full_labels = []
			full_embeddigns = []
			
			torch.no_grad()

			for images, labels in self.val_dataloader:

				images.to(self.device)
				embeddings = self.model(images)

				full_labels.append(labels)
				full_embeddigns.append(embeddings)
				
			tensor_embeddings = torch.cat(full_embeddigns)
			tensor_labels = torch.cat(full_labels)

			distances, actual_matches = generate_evaluation_pairs(
					tensor_embeddings, 
					tensor_labels,	
					tensor_embeddings.shape[0], 
					self.seed)

			metrics: VerificationMetrics = evaluate_verification(distances, actual_matches)

			stats.val_auc = metrics.auc
			stats.val_eer = metrics.eer
			stats.val_accuracy = metrics.best_accuracy
			stats.val_margin = metrics.mean_neg_dist - metrics.mean_pos_dist
			

			if best_accuracy < stats.val_accuracy:
				stats.is_best = True 
				best_accuracy = stats.val_accuracy
			
			epoch_stats.append(stats)

		return epoch_stats

