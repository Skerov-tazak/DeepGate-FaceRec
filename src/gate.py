from os import path

from PIL import Image
from torchvision.datasets.folder import is_image_file
from src.trainer import MetricTrainer
from src.data import get_eval_transforms
import pathlib
import torch

class SmartGate:
	def __init__(
			self,
			tau: float,
			trainer: MetricTrainer):
		
		self.tau = tau
		self.trainer = trainer
		self.authorised_tensor: torch.Tensor # (A,d) tensor with all tensors
		self.authorised: dict[torch.Tensor, str] # translates (1, d) tensors to labels
		self.transform = get_eval_transforms((128,128))

	def register_directory(self, batch_size, path: pathlib.Path | str):
		
		images: list[torch.Tensor] = []
		labels: list[str] = []
		path = pathlib.Path(path)
		file_count = len(list(path.iterdir()))
		current = 0
		for file in path.iterdir():
			if file.is_file():
				raw_image = Image.open(file).convert("RGB")
				assert isinstance(raw_image, torch.Tensor) #silence typechecker
				processed: torch.Tensor = self.transform(raw_image).unsqueeze(0)
				images.append(processed) 
				labels.append(file.name.split("0")[0])

		while current < file_count:
			if file_count - current > batch_size:
				real_batch_size = batch_size
			else:
				real_batch_size = (file_count - current) % batch_size

			# Take real_batch images together
			batch = torch.cat(images[current : current + real_batch_size]) 

			# predict all at once 
			embeddings = self.trainer.predict(batch)

			# aggregate all into one big tensor
			self.authorised_tensor = torch.cat((self.authorised_tensor, embeddings), dim=0)
			current += real_batch_size

		for embedding, label in zip(self.authorised_tensor.split(0), labels):
			self.authorised.update({embedding: label})

	def register_image(self, image_path: pathlib.Path | str):
		image_path = pathlib.Path(image_path)
		image_tensor = self.image_path_to_tensor(image_path)
		embedding = self.trainer.predict(image_tensor)
		self.authorised.update({embedding: image_path.name.split("0")[0]})
		self.authorised_tensor = torch.cat((self.authorised_tensor, embedding), dim=0)

	def image_path_to_tensor(self, path: pathlib.Path | str) -> torch.Tensor: 
		"""Returns a full (1,3,Size,Size) tensor"""

		path = pathlib.Path(path)
		if path.is_file():
			raw_image = Image.open(path).convert("RGB")
			assert isinstance(raw_image, torch.Tensor) #silence typechecker
			processed: torch.Tensor = self.transform(raw_image).unsqueeze(0)
			return processed
		else:
			raise ValueError
	
	def calcuate_smallest_distance(self, embedding: torch.Tensor) -> torch.return_types.min:
		if embedding.shape[0] != self.authorised_tensor.shape[1]:
			raise ValueError

		distances = torch.sum((self.authorised_tensor - embedding).square(), dim=1, keepdim=False)
		smallest = torch.min(distances, dim = 0, keepdim=False)

		return smallest

	def check_for_authorisation(self, image_path: pathlib.Path | str) -> tuple[bool, str]:
		image_tensor = self.image_path_to_tensor(image_path)
		embedding = self.trainer.predict(image_tensor)
		smallest_dist = self.calcuate_smallest_distance(embedding)

		if smallest_dist.values < self.tau:
			return (True, self.authorised[torch.split(self.authorised_tensor, 1)[smallest_dist.indices]])
		else:
			return (False, "Not Authorised")

	



