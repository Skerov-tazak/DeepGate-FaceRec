"""Online triplet mining strategies including Semi-Hard negative selection."""

from typing import Literal

import torch


def compute_pairwise_distances(embeddings: torch.Tensor, squared: bool = True) -> torch.Tensor:
	"""Computes the (B, B) pairwise Euclidean distance matrix for embeddings.

	Args:
		embeddings: Tensor of shape ``(B, d)``.
		squared: If ``True``, returns squared Euclidean distances ``||u - v||^2``.
			If ``False``, returns Euclidean distances ``||u - v||``.

	Returns:
		Pairwise distance matrix of shape ``(B, B)`` with non-negative entries.

	Raises:
		ValueError: If ``embeddings`` is not a 2-D tensor.
	"""
	if len(embeddings.shape) != 2:
		raise ValueError
	
	a = embeddings.unsqueeze(0) # yields (1,B,d)
	b = embeddings.unsqueeze(1) # yields (B,1,d)

	res = a - b # Now (B,B,d), [i][j] is ei - ej. 

	res = torch.sum(res ** 2, dim=2, keepdim=False)

	if squared:
		return res 
	else:
		return torch.sqrt(res)



def get_anchor_positive_and_negative_masks(
	labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Builds boolean masks for valid positive and negative pairs in a batch.

	Args:
		labels: 1-D tensor of shape ``(B,)`` containing integer identity class IDs.

	Returns:
		A tuple ``(pos_mask, neg_mask)`` of ``(B, B)`` boolean tensors:
			- ``pos_mask[i, j]`` is ``True`` iff ``labels[i] == labels[j]`` and ``i != j``.
			- ``neg_mask[i, j]`` is ``True`` iff ``labels[i] != labels[j]``.

	Raises:
		ValueError: If ``labels`` is not a 1-D tensor.

	Notes:
		- **Self-pair exclusion:** Every sample has distance ``0`` to itself, so the
		  diagonal ``(i == j)`` must be masked out of ``pos_mask``; otherwise every anchor
		  would trivially pair with itself as an effortless positive.
	"""
	a = labels.unsqueeze(0) # gets us (1,B)
	b = labels.unsqueeze(1) # gets us (B,1) 
	id = torch.eye(len(labels))
	
	res_neg = a - b # We will take all that have non zero value as true 

	neg_mask = res_neg != 0 

	res_pos = res_neg + id # We will take all taht have zero as true

	pos_mask = res_pos == 0

	return (pos_mask, neg_mask)


def mine_semi_hard_triplets(
	embeddings: torch.Tensor,
	labels: torch.Tensor,
	margin: float = 0.2,
	fallback: Literal["hardest", "none"] = "hardest",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	"""Mines online semi-hard negative triplets from a mini-batch.

	Triplets ``(anchor, positive, negative)=(a,p,n)`` are mined by iterating over
	all ordered positive pairs ``(a,p)`` in the provided batch,
	and selecting the negative ``n`` to be the hardest (closest to ``a``)
	among those lying inside the semi-hard margin band:

		D(a, p) < D(a, n) < D(a, p) + margin

	where ``D(., .)`` is the squared Euclidean distance.

	Args:
		embeddings: L2-normalized embeddings of shape ``(B, d)``.
		labels: 1-D identity labels of shape ``(B,)``.
		margin: Margin threshold ``alpha > 0`` matching ``TripletMarginLoss.margin``.
		fallback: Strategy when no negative lies strictly inside the semi-hard band:
			- ``'hardest'``: Selects the closest negative ``argmin_n D(a, n)`` across all
			  negatives in the batch so every ``(a, p)`` pair yields a triplet.
			- ``'none'``: Skips the ``(a, p)`` pair (strict FaceNet semi-hard mining).

	Returns:
		A tuple ``(anchors, positives, negatives)``, each of shape ``(M, d)``, where ``M``
		is the number of mined triplets. Returns ``(0, d)`` tensors if no valid triplets
		can be formed.

	Raises:
		ValueError: If ``margin <= 0``, ``fallback`` is invalid, or batch dimensions mismatch.

	Notes:
		- **Three regimes of negatives for an anchor-positive pair ``(a, p)``:**
		  1. *Hard negatives* (``D(a, n) <= D(a, p)``): Closer to the anchor than the
			 positive is. Produces large gradients, which can destabilize early training
			 if driven by mislabeled or heavily occluded faces.
		  2. *Semi-hard negatives* (``D(a, p) < D(a, n) < D(a, p) + margin``): Further
			 than the positive, yet still violating the margin. Provides steady, informative
			 gradients without collapse.
		  3. *Easy negatives* (``D(a, n) >= D(a, p) + margin``): Already satisfy the margin
			 and produce zero loss/gradient in ``TripletMarginLoss``.
		- **Why PK sampling matters:** A batch needs at least two samples per identity
		  (``K >= 2``) and at least two distinct identities (``P >= 2``) so that both
		  ``pos_mask`` and ``neg_mask`` are non-empty.
		- Using loops here is acceptable.
	"""
	raise NotImplementedError
