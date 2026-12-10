"""
	## mimetic_models.py \n
	*di D. Ciuonzo, G. Aceto, A. Montieri e A. Pescapè*

	---

	...
"""

#	####################################################################	#
#	Librerie

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import math

from Source.models import _FeatureClassifier

#	####################################################################	#
#	Funzioni di utilità (da viciEnzoh/qml-nids)

def get_padding(kernel, padding='same'):

	pad = kernel - 1

	if padding == 'same':
		if kernel % 2:
			return pad // 2, pad // 2
		else:
			return pad // 2, pad // 2 + 1

	return 0, 0

	# end

def get_output_dim(dimension, kernels, strides, dilatation=1, padding='same', return_paddings=False):

	out_dim = dimension
	paddings = []

	if padding == 'same':
		for kernel, stride in zip(kernels, strides):
			paddings.append(get_padding(kernel, padding))
			out_dim = (out_dim + stride - 1) // stride
	else:
		for kernel, stride in zip(kernels, strides):
			paddings.append(get_padding(kernel, padding))
			out_dim = (out_dim - kernel + stride) // stride

	if return_paddings:
		return out_dim, paddings

	return out_dim

	# end

#	####################################################################	#
#	Definizione dei modelli per i due tipi di input: PAYLOAD e HEADER.
#	Definizione del modello multimodale Aceto19MIMETIC.

class Aceto19CNN(nn.Module):
	"""Wang17-like network used as a single modality by Aceto19 for tests with PAYLOAD input."""

	def __init__(self, in_channels=1, num_classes=10, **kwargs):

		#	############################################################	#
		#	Inizializzazione.

		super().__init__()

		seq_length = kwargs['num_bytes'] or kwargs['num_pkts']
		in_channels = kwargs['num_fields'] or in_channels

		out_features_size = kwargs['out_features_size']
		if out_features_size == -1:
			out_features_size = 256

		# TODO: implement variational dropout
		# self.variational_dropout = kwargs.get('variational_dropout', False)
		# self.var_dropout_factor = kwargs.get('var_dropout_factor', 100)

		kernel = 25
		stride = 1
		self.pool_kernel = 3
		self.pool_stride = self.pool_kernel

		for padding in ['valid', 'same']:

			features_size, self.paddings = get_output_dim(
				seq_length,
				kernels=[kernel, self.pool_kernel, kernel, self.pool_kernel],
				strides=[stride, self.pool_stride, stride, self.pool_stride],
				padding=padding,
				return_paddings=True
			)

			# Apply padding 'same' at each layer.
			if features_size < 1:
				pass
			else:
				print(padding)
				break

			# end for padding

		scaling_factor = kwargs.get('scale', 1)
		filters = [math.ceil(16 * scaling_factor), math.ceil(32 * scaling_factor)]

		# This variable stores the name of the head layer, which can be useful for incremental learning experiments.
		self.head_var = 'fc'

		#	############################################################	#
		#	Main part of the network.

		self.conv1 = nn.Conv1d(in_channels, filters[0], kernel, stride=stride, padding=0)
		self.conv2 = nn.Conv1d(filters[0], filters[1], kernel, stride=stride, padding=0)
		self.fc1 = nn.Linear(features_size * filters[1], out_features_size)
		self.fc = nn.Linear(out_features_size, num_classes)

		self.activation = F.relu
		# self.activation = torch.tanh

		# end

	def forward(self, x):
		out = self.extract_features(x)
		out = self.activation(out)
		out = self.fc(out)

		return out

		# end

	def extract_features(self, x):
		# When one pass the Lopez input, features are treated as chennels.
		if len(x.size()) == 4:
			x = x.squeeze(dim=1).permute(0, 2, 1)

		out = F.pad(x, self.paddings[0])
		out = self.activation(self.conv1(out))
		out = F.pad(out, self.paddings[1])
		out = F.max_pool1d(out, self.pool_kernel, stride=self.pool_stride, padding=0)

		out = F.pad(out, self.paddings[2])
		out = self.activation(self.conv2(out))
		out = F.pad(out, self.paddings[3])
		out = F.max_pool1d(out, self.pool_kernel, stride=self.pool_stride, padding=0)

		out = torch.flatten(out, start_dim=1)

		# The dropout still works in eval mode. We explicitely avoid it's usage.
		if self.training:
			out = F.dropout(out, 0.2)

		out = self.fc1(out)

		return out

		# end

	# end class

class Aceto19RNN(nn.Module):
	"""Lopez17RNN-like network used as a single modality by Aceto19 for tests with HEADER input."""

	def __init__(self, in_channels=1, num_classes=10, **kwargs):

		#	############################################################	#
		#	Inizializzazione.

		super().__init__()

		num_fields = kwargs['num_fields']
		num_pkts = kwargs['num_pkts']

		out_features_size = kwargs['out_features_size']
		if out_features_size == -1:
			out_features_size = 256

		# TODO: implement variational dropout
		# self.variational_dropout = kwargs.get('variational_dropout', False)
		# self.var_dropout_factor = kwargs.get('var_dropout_factor', 100)

		scaling_factor = kwargs.get('scale', 1)
		filters = [math.ceil(64 * scaling_factor)]

		# This variable stores the name of the head layer, which can be useful for incremental learning experiments.
		self.head_var = 'fc'

		#	############################################################	#
		#	Main part of the network.

		# Il layer nn.GRU prende in ingresso:
		# - input_size (H_in): numero di feature per ciascun step (num_fields).
		# - hidden_size (H_out): dimensione dello stato nascosto (filters[0]).
		# - batch_first=True: imposta la shape dell'input a (N, L, H_in), dove N è la batch size e L la lunghezza della sequenza (num_input[0]).
		# Restituisce in uscita un tensore di shape (N, L, D * H_out), con D = 2 se bidirectional=True, altrimenti D = 1 (default).
		self.rnn = nn.GRU(num_fields, filters[0], batch_first=True, bidirectional=True)

		self.fc1 = nn.Linear(num_pkts * 2 * filters[0], out_features_size)  # L * D * H_out as input size
		self.fc = nn.Linear(out_features_size, num_classes)

		self.activation = F.relu
		# self.activation = torch.tanh

		# end

	def forward(self, x):
		out = self.extract_features(x)
		out = self.activation(out)
		out = self.fc(out)

		return out

		# end

	def extract_features(self, x):
		in_size = x.size()
		out = torch.reshape(x, (in_size[0], in_size[2], in_size[3]))

		# In the MIMETIC tf implementation, the entire BiGRU output is taken, then activated via ReLU, and flattened
		self.rnn.flatten_parameters()
		out, _ = self.rnn(out)
		out = self.activation(out)
		out = torch.flatten(out, start_dim=1)

		# The dropout still works in eval mode. We explicitely avoid it's usage.
		if self.training:
			out = F.dropout(out, 0.2)

		out = self.fc1(out)

		return out

		# end

	# end class

class Aceto19MIMETIC(nn.Module):
	"""MIMETIC multimodal model."""

	def __init__(self, in_channels=1, num_classes=10, **kwargs):

		#	############################################################	#
		#	Inizializzazione

		super().__init__()

		out_features_size = kwargs['out_features_size']
		if out_features_size == -1:
			out_features_size = 128

		# TODO: implement variational dropout
		# self.variational_dropout = kwargs.get('variational_dropout', False)
		# self.var_dropout_factor = kwargs.get('var_dropout_factor', 100)
			
		kwargs0 = dict(
			num_pkts=None, num_fields=None, num_bytes=kwargs['num_bytes'],
			out_features_size=kwargs['out_features_size'], scale=kwargs['scale']
		)
		kwargs1 = dict(
			num_pkts=kwargs['num_pkts'], num_fields=kwargs['num_fields'], num_bytes=None,
			out_features_size=kwargs['out_features_size'], scale=kwargs['scale']
		)

		# This variable stores the name of the head layer, which can be useful for incremental learning experiments.
		self.head_var = 'fc'

		# kwargs0 = dict(
		# 	num_pkts=None, num_fields=None, num_bytes=kwargs['num_bytes'],
		# 	out_features_size=kwargs['out_features_size'], scale=kwargs['scale'])
		# # TODO: implement variational dropout
		# 	# out_features_size=kwargs['out_features_size'],
		# 	# variational_dropout=self.variational_dropout, var_dropout_factor=self.var_dropout_factor)
		# kwargs1 = dict(
		# 	num_pkts=kwargs['num_pkts'], num_fields=kwargs['num_fields'], num_bytes=None,
		# 	out_features_size=kwargs['out_features_size'], scale=kwargs['scale'])
		# # TODO: implement variational dropout
		# 	# out_features_size=kwargs['out_features_size'],
		# 	# variational_dropout=self.variational_dropout, var_dropout_factor=self.var_dropout_factor)

		#	############################################################	#
		#	Main part of the network.

		# Modality-specific models
		self.modspec_models = nn.ModuleList([
			Aceto19CNN(in_channels=in_channels, **kwargs0),
			Aceto19RNN(in_channels=in_channels, **kwargs1)
		])

		modspec_features_sizes = [
			getattr(modspec_model, modspec_model.head_var).in_features
			for modspec_model in self.modspec_models
		]

		self.fc1 = nn.Linear(sum(modspec_features_sizes), out_features_size)
		self.fc = nn.Linear(out_features_size, num_classes)

		self.activation = F.relu
		# self.activation = torch.tanh

		self.return_concat_features = False

		# end

	def forward(self, xs):

		out = self.extract_features(xs)

		if self.return_concat_features:
			out = out[-1]

		out = self.activation(out)

		# The dropout still works in eval mode. We explicitely avoid it's usage.
		if self.training:
			out = F.dropout(out, 0.2)

		out = self.fc(out)

		return out

		# end

	def extract_features(self, xs):

		#	############################################################	#
		#	Extract features from each modality-specific model.
		#	Concatenate the features along the feature dimension.

		outs = [
			modspec_model.extract_features(x)
			for modspec_model, x in zip(self.modspec_models, xs)
		]

		out = self.activation(torch.cat(outs, 1))

		if self.training:  # The functional dropout still works in eval mode. We explicitely avoid it's usage.
			out = F.dropout(out, 0.2)

		#	############################################################	#
		#	TODO: implement variational dropout

		# elif self.variational_dropout:
		#     curr_seed = torch.seed()
		#     var_dropout_outs = []
		#     for i in range(self.var_dropout_factor):
		#         torch.manual_seed(i)
		#         var_dropout_outs.append(self.fc1(F.dropout(out, 0.2)))
		#     print(var_dropout_outs)
		#     input()
		#     torch.manual_seed(curr_seed)
		#     return torch.mean(torch.stack(var_dropout_outs))

		#	############################################################	#
		#	Apply the first fully connected layer to the concatenated features.

		out = self.fc1(out)

		if self.return_concat_features:
			outs.append(out)
			return outs

		return out

		# end

	# end class

#	####################################################################	#
#	Definizione aggiornata dei modelli di Aceto19 per l'integrazione con il framework attuale.

class _MIMETICClassifier(_FeatureClassifier):
	supported_inputs = frozenset({"mirage"})
	supported_encoders = frozenset({"mimetic"})

	def __init__(self, input_height, input_width, input_kind, num_classes):
		super().__init__(
			input_height, input_width, input_kind, num_classes, encoder_type="mimetic"
		)

		# end

	def _prepare_payload(self, x):
		if (
			not isinstance(x, torch.Tensor)
			or x.ndim != 3
			or x.shape[1:] != (1, self.num_bytes)
			or x.shape[0] == 0
			or not x.is_floating_point()
		):
			raise ValueError(
				"Errore nel caricamento del PAYLOAD in input: \n"
				f"Atteso: tensore floating point (B, 1, {self.num_bytes}). \n"
				f"Ricevuto: {x.shape} di tipo {x.dtype}."
			)

		return x

		# end

	# end class

class _MIMETICPayloadExtractor(nn.Module):
	output_dim = 256

	def __init__(self, num_bytes):
		super().__init__()

		kernel_size = 25
		pool_size = 3

		valid_size = num_bytes
		for _ in range(2):
			valid_size = (valid_size - kernel_size + 1) // pool_size

		use_same = valid_size < 1
		conv_padding = kernel_size // 2 if use_same else 0
		pool_padding = pool_size // 2 if use_same else 0

		feature_size = num_bytes
		for _ in range(2):
			feature_size += 2 * conv_padding - kernel_size + 1
			feature_size = (feature_size + 2 * pool_padding) // pool_size

		self.conv1 = nn.Conv1d(1, 16, kernel_size, padding=conv_padding)
		self.conv2 = nn.Conv1d(16, 32, kernel_size, padding=conv_padding)
		self.relu = nn.ReLU()
		self.pool_pad = nn.ConstantPad1d(pool_padding, 0.0) if use_same else nn.Identity()
		self.pool = nn.MaxPool1d(pool_size, stride=pool_size)
		self.dropout = nn.Dropout(0.2)
		self.fc1 = nn.Linear(self.conv2.out_channels * feature_size, self.output_dim)

		# end

	def forward(self, input, lengths=None):
		out = input

		for conv in (self.conv1, self.conv2):
			out = conv(out)
			out = self.relu(out)
			out = self.pool_pad(out)
			out = self.pool(out)

		out = out.flatten(start_dim=1)
		out = self.dropout(out)
		out = self.fc1(out)

		return out

		# end

	# end class

class _MIMETICHeaderExtractor(nn.Module):
	output_dim = 256

	def __init__(self, num_packets, num_fields):
		super().__init__()

		self.gru = nn.GRU(num_fields, 64, batch_first=True, bidirectional=True)
		self.relu = nn.ReLU()
		self.dropout = nn.Dropout(0.2)
		self.fc1 = nn.Linear(num_packets * 128, self.output_dim)

		# end

	def forward(self, input, lengths=None):

		out, _ = self.gru(input[:, 0])

		out = self.relu(out)
		out = out.flatten(start_dim=1)
		out = self.dropout(out)
		out = self.fc1(out)

		return out

		# end

	# end class

class _MIMETICFeatureExtractor(nn.Module):
	def __init__(self, num_bytes, num_packets, num_fields):
		super().__init__()

		self.payload = _MIMETICPayloadExtractor(num_bytes)
		self.header = _MIMETICHeaderExtractor(num_packets, num_fields)
		self.output_dim = self.payload.output_dim + self.header.output_dim

		# end

	def forward(self, input, lengths=None):
		payload, header = input

		out_p = self.payload(payload)
		out_h = self.header(header, lengths)
		out = torch.cat((out_p, out_h), dim=1)

		return out

		# end

	# end class

class MIMETICPayloadModel(_MIMETICClassifier):

	def __init__(self, input_height, input_width, input_kind, num_classes, num_bytes):

		super().__init__(input_height, input_width, input_kind, num_classes)

		self.num_bytes = num_bytes
		self.feature_extractor = _MIMETICPayloadExtractor(num_bytes)
		self.input_adapter = nn.ReLU()
		self.processing_block = nn.Identity()
		self.classifier = nn.Linear(self.feature_extractor.output_dim, num_classes)

		# end

	def _prepare_input(self, x, lengths):
		return self._prepare_payload(x), None

		# end

	# end class

class MIMETICHeaderModel(_MIMETICClassifier):

	def __init__(self, input_height, input_width, input_kind, num_classes):

		super().__init__(input_height, input_width, input_kind, num_classes)

		self.feature_extractor = _MIMETICHeaderExtractor(input_height, input_width)
		self.input_adapter = nn.ReLU()
		self.processing_block = nn.Identity()
		self.classifier = nn.Linear(self.feature_extractor.output_dim, num_classes)

		# end

	# end class

class MIMETICModel(_MIMETICClassifier):

	def __init__(self, input_height, input_width, input_kind, num_classes, num_bytes):

		super().__init__(input_height, input_width, input_kind, num_classes)

		self.num_bytes = num_bytes

		self.feature_extractor = _MIMETICFeatureExtractor(num_bytes, input_height, input_width)
		self.input_adapter = nn.Sequential(nn.ReLU(), nn.Dropout(0.2))
		self.processing_block = nn.Sequential(
			nn.Linear(self.feature_extractor.output_dim, 128),
			nn.ReLU(),
			nn.Dropout(0.2),
		)
		self.classifier = nn.Linear(128, num_classes)

		# end

	def _prepare_input(self, x, lengths):
		if not isinstance(x, (tuple, list)) or len(x) != 2:
			raise ValueError("MIMETIC richiede una coppia (payload, header).")

		payload = self._prepare_payload(x[0])
		header, lengths = super()._prepare_input(x[1], lengths)

		if payload.shape[0] != header.shape[0]:
			raise ValueError("PAYLOAD e HEADER devono avere la stessa batch size.")

		return (payload, header), lengths

		# end

	# end class
