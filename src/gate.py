from PIL import Image
from src.trainer import MetricTrainer
from src.data import get_eval_transforms
import pathlib
import torch

class SmartGate:
	def __init__(
			self,
			trainer: MetricTrainer):
		
		self.trainer = trainer
		self.authorised_tensor: torch.Tensor # (A,d) tensor with all tensors
		self.names: list[str]  = [] # translates (1, d) tensors to labels
		self.transform = get_eval_transforms((128,128))

	def register_directory(self, batch_size, path: pathlib.Path | str):
		
		images: list[torch.Tensor] = []
		path = pathlib.Path(path)
		file_count = len(list(path.iterdir()))
		current = 0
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

	def register_new_image(self, image_path: pathlib.Path | str):
		image_path = pathlib.Path(image_path)
		image_tensor = self.image_path_to_tensor(image_path)
		embedding = self.trainer.predict(image_tensor)
		self.names.append(image_path.name.split("0")[0])
		self.authorised_tensor = torch.cat((self.authorised_tensor, embedding), dim=0)

	def image_path_to_tensor(self, path: pathlib.Path | str) -> torch.Tensor: 
		"""Returns a full (1,3,Size,Size) tensor"""

		path = pathlib.Path(path)
		if path.is_file():
			raw_image = Image.open(path).convert("RGB")
			processed: torch.Tensor = self.transform(raw_image).unsqueeze(0)
			return processed
		else:
			raise ValueError
	
	def calcuate_smallest_distance(self, embedding: torch.Tensor) -> torch.return_types.min:
		if embedding.shape[1] != self.authorised_tensor.shape[1]:
			raise ValueError

		distances = torch.sum((self.authorised_tensor - embedding).square(), dim=1, keepdim=False)
		smallest = torch.min(distances, dim = 0, keepdim=False)

		return smallest

	def get_closest_match(self, image_path: pathlib.Path | str) -> tuple[bool, str]:
		image_tensor = self.image_path_to_tensor(image_path)
		embedding = self.trainer.predict(image_tensor)
		smallest_dist = self.calcuate_smallest_distance(embedding)

		return (True, self.names[smallest_dist.indices])

	



