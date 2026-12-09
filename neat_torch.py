"""Differentiable execution for test_neat.Genome (optional PyTorch dependency)."""
from __future__ import annotations

try:
	import torch
	from torch import nn
except ImportError as exc:
	raise ImportError("PyTorch optimization requires PyTorch. Install it with pip install torch.") from exc

from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from neat import Genome, TorchOptimizationConfig


class TorchGenome(nn.Module):
	"""Fixed-topology differentiable snapshot; rebuild after structural mutations.

	Forward accepts (batch, inputs) and returns (batch, outputs). Only nodes
	and enabled edges contributing to outputs are compiled. Biases are added
	AFTER activation, including at input nodes, as in the original Genome.
	"""

	def __init__(self, genome: Genome, *, device="cpu", dtype=torch.float64):
		super().__init__()
		self.genome = genome
		useful = set(genome.get_useful_nodes())
		self.order = [i for i in genome.topological_order() if i in useful]
		self.input_ids = tuple(genome.input_node_ids)
		self.output_ids = tuple(genome.output_node_ids)
		self.kinds = {i: genome.nodes[i].kind for i in self.order}
		self.activations = {i: genome.nodes[i].activation for i in self.order}
		self.aggregations = {i: genome.nodes[i].aggregation for i in self.order}
		self.connections = [c for c in genome.connections
		                    if c.enabled and c.out_node in useful and c.in_node in useful]
		self.incoming = {i: [] for i in self.order}
		for k, c in enumerate(self.connections):
			self.incoming[c.out_node].append((c.in_node, k))
		self.bias_index = {i: k for k, i in enumerate(self.order)}
		self.weights = nn.Parameter(torch.tensor([c.weight for c in self.connections],
		                                         device=device, dtype=dtype))
		self.biases = nn.Parameter(torch.tensor([genome.nodes[i].bias for i in self.order],
		                                        device=device, dtype=dtype))

	@staticmethod
	def activate(name, total):
		if name == "linear":
			return total
		if name == "sigmoid":
			# Original scalar sigmoid saturates exactly outside [-10, 10].
			return torch.where(total > 10, torch.ones_like(total),
			                   torch.where(total < -10, torch.zeros_like(total), torch.sigmoid(total)))
		if name == "reLU":
			return torch.relu(total)
		if name == "tanh":
			return torch.tanh(total)
		if name == "cos":
			return torch.cos(total)
		if name == "sqrt":
			return torch.sqrt(torch.relu(total))
		raise ValueError(f"Unsupported activation in torch: {name}")

	def forward(self, inputs):
		if inputs.ndim != 2 or inputs.shape[1] != len(self.input_ids):
			raise ValueError("Expected inputs with shape (batch, n_inputs)")
		values = {i: inputs[:, k] for k, i in enumerate(self.input_ids)}
		for i in self.order:
			if self.kinds[i] == "input":
				total = values[i]
			else:
				terms = [values[src] * self.weights[k] for src, k in self.incoming[i]]
				aggregation = self.aggregations[i]
				if aggregation == "sum":
					total = torch.stack(terms).sum(0) if terms else inputs.new_zeros(inputs.shape[0])
				elif aggregation == "product":
					total = torch.stack(terms).prod(0) if terms else inputs.new_ones(inputs.shape[0])
				else:
					raise ValueError(f"Unknown aggregation: {aggregation}")
			values[i] = self.activate(self.activations[i], total) + self.biases[self.bias_index[i]]
		return torch.stack([values[i] for i in self.output_ids], dim=1)

	@torch.no_grad()
	def update_genome(self):
		"""Write parameters back to the same genome, without changing its topology."""
		for c, w in zip(self.connections, self.weights.detach().cpu().tolist()):
			c.weight = w
		for i, b in zip(self.order, self.biases.detach().cpu().tolist()):
			self.genome.nodes[i].bias = b


def prepare_data(inputs, targets, *, config: TorchOptimizationConfig):
	dtype = getattr(torch, config.dtype)
	x = torch.as_tensor(inputs, dtype=dtype, device=config.device).detach()
	y = torch.as_tensor(targets, dtype=dtype, device=config.device).detach()
	if y.ndim == 1:
		y = y.unsqueeze(1)
	if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] == 0:
		raise ValueError("Expected nonempty inputs (N, n_inputs) and targets (N, n_outputs)")
	if not torch.isfinite(x).all() or not torch.isfinite(y).all():
		raise ValueError("Training data must be finite")
	return x, y


_OPTIMIZERS = {name.lower(): getattr(torch.optim, name) for name in
               ("Adam", "AdamW", "SGD", "RMSprop", "Adagrad", "LBFGS", "Adadelta", "Adamax", "Rprop")}


def optimize_genome(genome: Genome, inputs, targets, config: TorchOptimizationConfig, *, prepared=False) -> float:
	"""Optimize and inherit the best finite parameters found (full-batch training).

	Return training loss. If no finite loss exists, return infinity and leave
	the genome unchanged. A bad gradient/step stops training and retains the
	best observed parameters. This protects the TRAINING loss, not an arbitrary
	external fitness callback or validation loss.
	"""
	if not prepared:
		inputs, targets = prepare_data(inputs, targets, config=config)
	if inputs.shape[1] != len(genome.input_node_ids) or targets.shape[1] != len(genome.output_node_ids):
		raise ValueError("Training data dimensions do not match the genome")
	model = TorchGenome(genome, device=config.device, dtype=getattr(torch, config.dtype))
	params = [p for p in model.parameters() if p.numel() > 0]
	loss_fn = config.loss_function if config.loss_function is not None else nn.MSELoss()
	if isinstance(loss_fn, nn.Module):
		loss_fn = loss_fn.to(device=config.device, dtype=getattr(torch, config.dtype))
	if isinstance(config.optimizer, str):
		factory = _OPTIMIZERS.get(config.optimizer.lower())
		if factory is None:
			raise ValueError(
				f"Unknown optimizer {config.optimizer!r}. Choose from {', '.join(_OPTIMIZERS)} or provide an optimizer factory.")
	elif callable(config.optimizer):
		factory = config.optimizer
	else:
		raise TypeError("optimizer must be a name or an optimizer factory")
	optimizer = factory(params, lr=config.learning_rate, **config.optimizer_kwargs)
	is_lbfgs = isinstance(optimizer, torch.optim.LBFGS)
	# Clipping changes the gradient used by line search / quasi-Newton updates.
	if is_lbfgs and config.gradient_clip is not None:
		raise ValueError("gradient_clip is not supported with LBFGS")

	def evaluate():
		loss = loss_fn(model(inputs), targets)
		if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
			raise ValueError("loss_function must return a scalar tensor")
		return loss

	def closure():
		optimizer.zero_grad()
		loss = evaluate()
		if not torch.isfinite(loss):
			raise FloatingPointError("Non-finite training loss")
		loss.backward()
		if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
			raise FloatingPointError("Non-finite gradient")
		if config.gradient_clip is not None:
			norm = nn.utils.clip_grad_norm_(params, config.gradient_clip)
			if not torch.isfinite(norm):
				raise FloatingPointError("Non-finite gradient norm")
		return loss

	with torch.no_grad():
		best_loss = float(evaluate().item())
		if not torch.isfinite(torch.tensor(best_loss, dtype=torch.float64)):
			return float("inf")
		best_params = [p.detach().clone() for p in params]
	improved = False
	for _ in range(config.steps):
		try:
			if is_lbfgs:
				optimizer.step(closure)
			else:
				closure()
				optimizer.step()
		except FloatingPointError:
			break
		with torch.no_grad():
			if any(not torch.isfinite(p).all() for p in params):
				break
			loss = evaluate()
			if not torch.isfinite(loss):
				break
			value = loss.item()
			if value < best_loss:
				best_loss = value
				best_params = [p.detach().clone() for p in params]
				improved = True
	if improved:
		with torch.no_grad():
			for p, best in zip(params, best_params):
				p.copy_(best)
		model.update_genome()
	return best_loss
