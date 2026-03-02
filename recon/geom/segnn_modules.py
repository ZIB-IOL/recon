"""
SE(3)-equivariant graph modules used by RECON (SEGNN + IE-AE pieces).
"""
from math import sqrt

import numpy as np
import torch
import torch.nn as nn
from torch_scatter import scatter_mean
from torch_geometric.nn import MessagePassing, global_mean_pool, global_add_pool, global_max_pool
from e3nn.nn import BatchNorm, Gate
from e3nn.o3 import Irreps, FullyConnectedTensorProduct


class O3TensorProduct(nn.Module):
    """ A bilinear layer, computing CG tensorproduct and normalising them. """

    def __init__(self, irreps_in1, irreps_out, irreps_in2=None, tp_rescale=True) -> None:
        super().__init__()

        self.irreps_in1 = irreps_in1
        self.irreps_out = irreps_out
        # Init irreps_in2
        if irreps_in2 == None:
            self.irreps_in2_provided = False
            self.irreps_in2 = Irreps("1x0e")
        else:
            self.irreps_in2_provided = True
            self.irreps_in2 = irreps_in2
        self.tp_rescale = tp_rescale

        # Build the layers
        self.tp = FullyConnectedTensorProduct(
            irreps_in1=self.irreps_in1,
            irreps_in2=self.irreps_in2,
            irreps_out=self.irreps_out, shared_weights=True, normalization='component')

        # For each zeroth order output irrep we need a bias
        self.irreps_out_orders = [int(irrep_str[-2]) for irrep_str in str(irreps_out).split('+')]
        self.irreps_out_dims = [int(irrep_str.split('x')[0]) for irrep_str in str(irreps_out).split('+')]
        self.irreps_out_slices = irreps_out.slices()
        self.biases = []
        self.biases_slices = []
        self.biases_slice_idx = []
        for slice_idx in range(len(self.irreps_out_orders)):
            if self.irreps_out_orders[slice_idx] == 0:
                out_slice = irreps_out.slices()[slice_idx]
                out_bias = torch.zeros(self.irreps_out_dims[slice_idx], dtype=self.tp.weight.dtype)
                self.biases += [out_bias]
                self.biases_slices += [out_slice]
                self.biases_slice_idx += [slice_idx]

        # Initialize the correction factors
        self.slices_sqrt_k = {}

        self.tensor_product_init()
        self.vectorise()

    def tensor_product_init(self) -> None:
        with torch.no_grad():
            slices_fan_in = {}
            for weight, instr in zip(self.tp.weight_views(), self.tp.instructions):
                slice_idx = instr[2]
                mul_1, mul_2, mul_out = weight.shape
                fan_in = mul_1 * mul_2
                slices_fan_in[slice_idx] = (slices_fan_in[slice_idx] +
                                            fan_in if slice_idx in slices_fan_in.keys() else fan_in)
            for weight, instr in zip(self.tp.weight_views(), self.tp.instructions):
                slice_idx = instr[2]
                if self.tp_rescale:
                    sqrt_k = 1 / sqrt(slices_fan_in[slice_idx])
                else:
                    sqrt_k = 1.
                weight.data.uniform_(-sqrt_k, sqrt_k)
                self.slices_sqrt_k[slice_idx] = (self.irreps_out_slices[slice_idx], sqrt_k)

            for (out_slice_idx, out_slice, out_bias) in zip(self.biases_slice_idx, self.biases_slices, self.biases):
                sqrt_k = 1 / sqrt(slices_fan_in[out_slice_idx])
                out_bias.uniform_(-sqrt_k, sqrt_k)

    def vectorise(self):
        if len(self.biases) > 0:
            with torch.no_grad():
                self.biases = torch.cat(self.biases, dim=0)
            self.biases = nn.Parameter(self.biases)

            bias_idx = torch.LongTensor()
            for slice_idx in range(len(self.irreps_out_orders)):
                if self.irreps_out_orders[slice_idx] == 0:
                    out_slice = self.irreps_out.slices()[slice_idx]
                    bias_idx = torch.cat((bias_idx, torch.arange(out_slice.start, out_slice.stop).long()), dim=0)

            self.register_buffer("bias_idx", bias_idx, persistent=False)
        else:
            self.biases = None

        sqrt_k_correction = torch.zeros(self.irreps_out.dim)
        for instr in self.tp.instructions:
            slice_idx = instr[2]
            slice, sqrt_k = self.slices_sqrt_k[slice_idx]
            sqrt_k_correction[slice] = sqrt_k

        self.register_buffer("sqrt_k_correction", sqrt_k_correction, persistent=False)

    def forward_tp_rescale_bias(self, data_in1, data_in2=None) -> torch.Tensor:
        if data_in2 == None:
            data_in2 = torch.ones_like(data_in1[:, 0:1])

        data_out = self.tp(data_in1, data_in2)

        if self.tp_rescale:
            data_out /= self.sqrt_k_correction

        if self.biases is not None:
            data_out[:, self.bias_idx] += self.biases
        return data_out

    def forward(self, data_in1, data_in2=None) -> torch.Tensor:
        data_out = self.forward_tp_rescale_bias(data_in1, data_in2)
        return data_out


class O3TensorProductSwishGate(O3TensorProduct):
    def __init__(self, irreps_in1, irreps_out, irreps_in2=None) -> None:
        irreps_g_scalars = Irreps(str(irreps_out[0]))
        irreps_g_gate = Irreps("{}x0e".format(irreps_out.num_irreps - irreps_g_scalars.num_irreps))
        irreps_g_gated = Irreps(str(irreps_out[1:]))
        irreps_g = (irreps_g_scalars + irreps_g_gate + irreps_g_gated).simplify()

        super(O3TensorProductSwishGate, self).__init__(irreps_in1, irreps_g, irreps_in2)
        if irreps_g_gated.num_irreps > 0:
            self.gate = Gate(irreps_g_scalars, [nn.SiLU()], irreps_g_gate, [torch.sigmoid], irreps_g_gated)
        else:
            self.gate = nn.SiLU()

    def forward(self, data_in1, data_in2=None) -> torch.Tensor:
        data_out = self.forward_tp_rescale_bias(data_in1, data_in2)
        data_out = self.gate(data_out)
        return data_out


class O3SwishGate(torch.nn.Module):
    def __init__(self, irreps_g_scalars, irreps_g_gate, irreps_g_gated) -> None:
        super().__init__()
        if irreps_g_gated.num_irreps > 0:
            self.gate = Gate(irreps_g_scalars, [nn.SiLU()], irreps_g_gate, [torch.sigmoid], irreps_g_gated)
        else:
            self.gate = nn.SiLU()

    def forward(self, data_in) -> torch.Tensor:
        data_out = self.gate(data_in)
        return data_out


class InstanceNorm(nn.Module):
    def __init__(self, irreps, eps=1e-5, affine=True, reduce='mean', normalization='component'):
        super().__init__()

        self.irreps = Irreps(irreps)
        self.eps = eps
        self.affine = affine

        num_scalar = sum(mul for mul, ir in self.irreps if ir.l == 0)
        num_features = self.irreps.num_irreps

        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_scalar))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

        assert reduce in ['mean', 'max']
        self.reduce = reduce

        assert normalization in ['norm', 'component']
        self.normalization = normalization

    def forward(self, input: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        N, dim = input.shape
        out_fields = []

        ix = 0
        w_index = 0
        b_index = 0

        for mul, ir in self.irreps:
            d = ir.dim
            field_2d = input[:, ix: ix + mul * d]
            ix += mul * d

            field_3d = field_2d.view(N, mul, d)

            if ir.l == 0:
                flattened = field_3d.reshape(N, -1)
                if self.reduce == 'mean':
                    mean_2d = global_mean_pool(flattened, batch)
                else:
                    mean_2d = global_max_pool(flattened, batch)
                mean_3d = mean_2d.view(-1, mul, d)
                field_3d = field_3d - mean_3d[batch]

            if self.normalization == 'norm':
                field_norm = field_3d.pow(2).sum(dim=-1)
            else:
                field_norm = field_3d.pow(2).mean(dim=-1)

            if self.reduce == 'mean':
                field_norm_b = global_mean_pool(field_norm, batch)
            else:
                field_norm_b = global_max_pool(field_norm, batch)

            field_scale = (field_norm_b + self.eps).pow(-0.5)

            if self.affine:
                w_slice = self.weight[w_index: w_index + mul]
                w_index += mul
                field_scale = field_scale * w_slice.unsqueeze(0)

            field_3d = field_3d * field_scale[batch].unsqueeze(-1)

            if self.affine and ir.l == 0 and d == 1:
                bias_slice = self.bias[b_index: b_index + mul]
                b_index += mul
                field_3d = field_3d + bias_slice.view(1, mul, 1)

            out_fields.append(field_3d.view(N, mul * d))

        output = torch.cat(out_fields, dim=-1)
        return output


class SEGNNLayer(MessagePassing):
    def __init__(
        self,
        input_irreps,
        hidden_irreps,
        output_irreps,
        edge_attr_irreps,
        node_attr_irreps,
        norm=None,
        additional_message_irreps=None,
    ):
        super().__init__(node_dim=-2, aggr="add")
        self.hidden_irreps = hidden_irreps

        message_input_irreps = (2 * input_irreps + additional_message_irreps).simplify()
        update_input_irreps = (input_irreps + hidden_irreps).simplify()

        self.message_layer_1 = O3TensorProductSwishGate(
            message_input_irreps, hidden_irreps, edge_attr_irreps
        )
        self.message_layer_2 = O3TensorProductSwishGate(
            hidden_irreps, hidden_irreps, edge_attr_irreps
        )
        self.update_layer_1 = O3TensorProductSwishGate(
            update_input_irreps, hidden_irreps, node_attr_irreps
        )
        self.update_layer_2 = O3TensorProduct(
            hidden_irreps, hidden_irreps, node_attr_irreps
        )

        self.setup_normalisation(norm)

    def setup_normalisation(self, norm):
        self.norm = norm
        self.feature_norm = None
        self.message_norm = None

        if norm == "batch":
            self.feature_norm = BatchNorm(self.hidden_irreps)
            self.message_norm = BatchNorm(self.hidden_irreps)
        elif norm == "instance":
            self.feature_norm = InstanceNorm(self.hidden_irreps)

    def forward(
        self,
        x,
        edge_index,
        edge_attr,
        node_attr,
        batch,
        additional_message_features=None,
    ):
        x = self.propagate(
            edge_index,
            x=x,
            node_attr=node_attr,
            edge_attr=edge_attr,
            additional_message_features=additional_message_features,
        )
        if self.feature_norm:
            if self.norm == "batch":
                x = self.feature_norm(x)
            elif self.norm == "instance":
                x = self.feature_norm(x, batch)
        return x

    def message(self, x_i, x_j, edge_attr, additional_message_features):
        if additional_message_features is None:
            input = torch.cat((x_i, x_j), dim=-1)
        else:
            input = torch.cat((x_i, x_j, additional_message_features), dim=-1)

        message = self.message_layer_1(input, edge_attr)
        message = self.message_layer_2(message, edge_attr)

        if self.message_norm:
            message = self.message_norm(message)
        return message

    def update(self, message, x, node_attr):
        input = torch.cat((x, message), dim=-1)
        update = self.update_layer_1(input, node_attr)
        update = self.update_layer_2(update, node_attr)
        x += update
        return x


class SEGNN(nn.Module):
    def __init__(
        self,
        input_irreps=Irreps("5x0e"),
        hidden_irreps=Irreps("100x0e + 64x1o + 16x2e + 8x3o"),
        output_irreps=Irreps("1x0e"),
        edge_attr_irreps=Irreps.spherical_harmonics(3),
        node_attr_irreps=Irreps.spherical_harmonics(3),
        num_layers=4,
        norm="instance",
        pool="avg",
        task="graph",
        additional_message_irreps=Irreps("1x0e"),
        d_inv=16,
        d_eq=8,
    ):
        super().__init__()
        self.task = task
        self.pool_type = pool
        self.norm_type = norm
        self.d_inv = d_inv
        self.d_eq = d_eq

        self.embedding_layer = O3TensorProduct(
            input_irreps, hidden_irreps, node_attr_irreps
        )

        layers = []
        for _ in range(num_layers):
            layers.append(
                SEGNNLayer(
                    hidden_irreps,
                    hidden_irreps,
                    hidden_irreps,
                    edge_attr_irreps,
                    node_attr_irreps,
                    norm=norm,
                    additional_message_irreps=additional_message_irreps,
                )
            )
        self.layers = nn.ModuleList(layers)

        self.pre_pool1 = O3TensorProductSwishGate(
            hidden_irreps, hidden_irreps, node_attr_irreps
        )
        self.pre_pool2 = O3TensorProduct(
            hidden_irreps, hidden_irreps, node_attr_irreps
        )

        if self.d_inv is not None and self.d_eq is not None:
            self.node_level_out_irreps = Irreps(f"{self.d_inv}x0e + {self.d_eq}x1o").simplify()
            self.final_projection = O3TensorProductSwishGate(
                hidden_irreps, self.node_level_out_irreps
            )
        else:
            self.node_level_out_irreps = None
            self.final_projection = None

        if task == "graph":
            self.init_pooler(pool)

    def init_pooler(self, pool):
        if pool == "avg":
            self.pooler = global_mean_pool
        elif pool == "sum":
            self.pooler = global_add_pool

    def catch_isolated_nodes(self, graph):
        if (
            graph.has_isolated_nodes()
            and graph.edge_index.max().item() + 1 != graph.num_nodes
        ):
            nr_add_attr = graph.num_nodes - (graph.edge_index.max().item() + 1)
            add_attr = graph.node_attr.new_tensor(
                np.zeros((nr_add_attr, graph.node_attr.shape[-1]))
            )
            graph.node_attr = torch.cat((graph.node_attr, add_attr), dim=0)
        graph.node_attr[:, 0] = 1.0

    def forward(self, graph):
        x, edge_index, edge_attr, node_attr, batch = (
            graph.x,
            graph.edge_index,
            graph.edge_attr,
            graph.node_attr,
            graph.batch,
        )
        try:
            additional_message_features = graph.additional_message_features
        except AttributeError:
            additional_message_features = None

        self.catch_isolated_nodes(graph)

        x = self.embedding_layer(x, node_attr)
        for layer in self.layers:
            x = layer(
                x, edge_index, edge_attr, node_attr, batch, additional_message_features
            )
        x = self.pre_pool1(x, node_attr)
        x = self.pre_pool2(x, node_attr)
        x = self.pooler(x, batch)
        return x

    def forward_nodelevel(self, graph):
        x, edge_index, edge_attr, node_attr, batch = (
            graph.x,
            graph.edge_index,
            graph.edge_attr,
            graph.node_attr,
            graph.batch,
        )
        try:
            additional_message_features = graph.additional_message_features
        except AttributeError:
            additional_message_features = None

        self.catch_isolated_nodes(graph)

        x = self.embedding_layer(x, node_attr)

        for layer in self.layers:
            x = layer(
                x, edge_index, edge_attr, node_attr, batch, additional_message_features
            )

        x = self.pre_pool1(x, node_attr)
        x = self.pre_pool2(x, node_attr)
        x = self.final_projection(x)
        return x


class IEEncoder(nn.Module):
    def __init__(
        self,
        hidden_irreps=Irreps("100x0e + 64x1o + 16x2e + 8x3o"),
        num_layers=4,
        norm="instance",
        d_inv=16,
        d_eq=8,
        d_inv_out=128,
        use_translation=True,
        hparams=[],
    ):
        super().__init__()
        self.num_layers = hparams.num_layers if hasattr(hparams, 'num_layers') else num_layers
        self.norm = hparams.norm if hasattr(hparams, 'norm') else norm
        self.d_inv = hparams.d_inv if hasattr(hparams, 'd_inv') else d_inv
        self.d_eq = hparams.d_eq if hasattr(hparams, 'd_eq') else d_eq
        if hasattr(hparams, "hidden_irreps"):
            val = getattr(hparams, "hidden_irreps")
            self.hidden_irreps = val if isinstance(val, Irreps) else Irreps(str(val))
        else:
            self.hidden_irreps = Irreps(str(hidden_irreps))

        self.d_inv_out = hparams.d_inv_proj if hasattr(hparams, 'd_inv_proj') else d_inv_out
        self.use_translation = hparams.use_translation if hasattr(hparams, 'use_translation') else use_translation

        self.segnn = SEGNN(
            hidden_irreps=self.hidden_irreps,
            num_layers=self.num_layers,
            norm=self.norm,
            d_inv=self.d_inv,
            d_eq=self.d_eq,
        )

        self.mlp_inv = nn.Linear(self.d_inv, self.d_inv_out)

        self.input_eq_mlp_irreps = Irreps(f"{self.d_eq}x1o").simplify()

        if self.use_translation:
            self.output_eq_mlp_irreps = Irreps("3x1o").simplify()
        else:
            self.output_eq_mlp_irreps = Irreps("2x1o").simplify()

        self.mlp_eq = O3TensorProductSwishGate(
            self.input_eq_mlp_irreps, self.output_eq_mlp_irreps
        )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.mlp_inv.weight)
        if self.mlp_inv.bias is not None:
            nn.init.zeros_(self.mlp_inv.bias)

    def forward(self, graph):
        node_emb = self.segnn.forward_nodelevel(graph)
        batch = graph.batch
        batch_size = batch.max().item() + 1

        node_s = node_emb[:, :self.d_inv]
        node_v_flat = node_emb[:, self.d_inv:]

        s_pool = scatter_mean(node_s, batch, dim=0, dim_size=batch_size)
        v_pool_flat = scatter_mean(node_v_flat, batch, dim=0, dim_size=batch_size)

        z_inv = self.mlp_inv(s_pool)

        eq_out_equivariant = self.mlp_eq(v_pool_flat)

        y1 = eq_out_equivariant[:, 0:3]
        y2 = eq_out_equivariant[:, 3:6]

        if self.use_translation:
            transl_part = eq_out_equivariant[:, 6:9]
        else:
            transl_part = torch.zeros(batch_size, 3, device=node_emb.device)

        eps = 1e-8
        y1_norm_val = torch.linalg.norm(y1, dim=-1, keepdim=True)
        y1n = y1 / (y1_norm_val + eps)

        dot12 = torch.sum(y1n * y2, dim=-1, keepdim=True)
        y2_orth = y2 - dot12 * y1n

        y2_orth_norm_val = torch.linalg.norm(y2_orth, dim=-1, keepdim=True)
        y2n = y2_orth / (y2_orth_norm_val + eps)

        y3c = torch.cross(y1n, y2n, dim=-1)

        R = torch.stack([y1n, y2n, y3c], dim=2)

        return z_inv, R, transl_part


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.net(x)


class PositionDecoder(nn.Module):
    def __init__(
        self,
        z_inv_dim=256,
        hidden_dim=256,
        max_num_nodes=29,
        num_res_blocks=4,
        dropout_prob=0.0,
    ):
        super().__init__()
        self.max_num_nodes = max_num_nodes

        self.input_layer = nn.Sequential(
            nn.Linear(z_inv_dim, hidden_dim),
            nn.ReLU(),
        )

        blocks = []
        for _ in range(num_res_blocks):
            block = [ResidualBlock(hidden_dim), nn.ReLU()]
            if dropout_prob > 0.0:
                block.append(nn.Dropout(dropout_prob))
            blocks.append(nn.Sequential(*block))
        self.res_blocks = nn.ModuleList(blocks)

        self.output_layer = nn.Linear(hidden_dim, max_num_nodes * 3)

    def forward(self, z_inv):
        x = self.input_layer(z_inv)
        for blk in self.res_blocks:
            x = blk(x)
        pos_out = self.output_layer(x)
        B = z_inv.size(0)
        pos_out = pos_out.view(B, self.max_num_nodes, 3)
        return pos_out


class AtomDecoder(nn.Module):
    def __init__(
        self,
        z_inv_dim=256,
        hidden_dim=256,
        max_num_nodes=29,
        atom_type_num=5,
        num_res_blocks=4,
        dropout_prob=0.0,
    ):
        super().__init__()
        self.max_num_nodes = max_num_nodes
        self.atom_type_num = atom_type_num

        self.input_layer = nn.Sequential(
            nn.Linear(z_inv_dim, hidden_dim),
            nn.ReLU(),
        )

        blocks = []
        for _ in range(num_res_blocks):
            block = [ResidualBlock(hidden_dim), nn.ReLU()]
            if dropout_prob > 0.0:
                block.append(nn.Dropout(dropout_prob))
            blocks.append(nn.Sequential(*block))
        self.res_blocks = nn.ModuleList(blocks)

        self.output_layer = nn.Linear(hidden_dim, max_num_nodes * atom_type_num)

    def forward(self, z_inv):
        x = self.input_layer(z_inv)
        for blk in self.res_blocks:
            x = blk(x)
        out = self.output_layer(x)
        B = z_inv.size(0)
        out = out.view(B, self.max_num_nodes, self.atom_type_num)
        return out


class IEDecoder(nn.Module):
    def __init__(
        self,
        z_inv_dim=256,
        max_num_nodes=29,
        atom_type_num=5,
        hidden_dim=256,
        num_res_blocks=4,
        dropout_prob=0.0,
        hparams=[],
    ):
        super().__init__()
        self.z_inv_dim = hparams.d_inv_proj if hasattr(hparams, 'd_inv_proj') else z_inv_dim
        self.atom_type_num = hparams.atom_type_num if hasattr(hparams, 'atom_type_num') else atom_type_num
        self.max_num_nodes = hparams.max_num_nodes if hasattr(hparams, 'max_num_nodes') else max_num_nodes
        self.hidden_dim = hparams.hidden_dim_decoder if hasattr(hparams, 'hidden_dim_decoder') else hidden_dim
        self.num_res_blocks = hparams.num_res_blocks if hasattr(hparams, 'num_res_blocks') else num_res_blocks
        self.dropout_prob = hparams.dropout_prob if hasattr(hparams, 'dropout_prob') else dropout_prob

        self.position_decoder = PositionDecoder(
            z_inv_dim=self.z_inv_dim,
            hidden_dim=self.hidden_dim,
            max_num_nodes=self.max_num_nodes,
            num_res_blocks=self.num_res_blocks,
            dropout_prob=self.dropout_prob,
        )

        self.atom_type_decoder = AtomDecoder(
            z_inv_dim=self.z_inv_dim,
            hidden_dim=self.hidden_dim,
            max_num_nodes=self.max_num_nodes,
            atom_type_num=self.atom_type_num,
            num_res_blocks=self.num_res_blocks,
            dropout_prob=self.dropout_prob,
        )

    def forward(self, z_inv):
        canon_pos = self.position_decoder(z_inv)
        atom_logits = self.atom_type_decoder(z_inv)
        return canon_pos, atom_logits


class MatrixFisherPredictor(nn.Module):
    def __init__(
        self,
        hidden_irreps=Irreps("100x0e + 64x1o + 16x2e + 8x3o"),
        num_layers=4,
        norm="instance",
        d_inv=256,
        hparams=None,
    ):
        super().__init__()
        if hparams is not None:
            self.num_layers = hparams.ssl_num_layers
            self.norm = hparams.ssl_norm
            self.d_inv = hparams.ssl_hidden_dim
            val = getattr(hparams, "ssl_hidden_irreps")
            self.hidden_irreps = val if isinstance(val, Irreps) else Irreps(str(val))
        else:
            self.num_layers = num_layers
            self.norm = norm
            self.d_inv = d_inv
            self.hidden_irreps = hidden_irreps

        self.segnn = SEGNN(
            hidden_irreps=self.hidden_irreps,
            num_layers=self.num_layers,
            norm=self.norm,
            task="graph",
            pool="avg",
            d_inv=None,
            d_eq=None,
        )

        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_irreps.dim, self.d_inv),
            nn.ReLU(),
            ResidualBlock(self.d_inv),
            nn.Linear(self.d_inv, 9),
        )

    def forward(self, graph):
        x = self.segnn(graph)
        F_flat = self.mlp(x)
        batch_size = F_flat.shape[0]
        Fm = F_flat.view(batch_size, 3, 3)
        return Fm

    def to_device(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return self.to(device)


class CenteringPredictor(nn.Module):
    def __init__(
        self,
        hidden_irreps=Irreps("100x0e + 64x1o + 16x2e + 8x3o"),
        num_layers=4,
        norm="instance",
        d_inv=256,
        hparams=None,
    ):
        super().__init__()
        self.num_layers = getattr(hparams, 'ssl_num_layers', num_layers)
        self.norm = getattr(hparams, 'ssl_norm', norm)
        self.d_inv = getattr(hparams, 'ssl_hidden_dim', d_inv)

        val = getattr(hparams, 'ssl_hidden_irreps', hidden_irreps)
        self.hidden_irreps = val if isinstance(val, Irreps) else Irreps(str(val))

        self.segnn = SEGNN(
            hidden_irreps=self.hidden_irreps,
            num_layers=self.num_layers,
            norm=self.norm,
            task="graph",
            pool="avg",
            d_inv=None,
            d_eq=None,
        )

        segnn_output_dim = self.hidden_irreps.dim
        self.mlp = nn.Sequential(
            nn.Linear(segnn_output_dim, self.d_inv),
            nn.ReLU(),
            ResidualBlock(self.d_inv),
            nn.Linear(self.d_inv, 6),
        )

        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, graph):
        graph_embedding = self.segnn(graph)
        rot_params = self.mlp(graph_embedding)

        y1 = rot_params[:, :3]
        y2 = rot_params[:, 3:]
        eps = 1e-8
        batch_size = graph_embedding.shape[0]
        device = graph_embedding.device

        R_list = []
        for b in range(batch_size):
            y1b = y1[b]
            y2b = y2[b]
            y1n = y1b / (torch.norm(y1b, p=2, dim=-1, keepdim=True) + eps)
            dot12 = torch.sum(y1n * y2b, dim=-1, keepdim=True)
            y2p = y2b - dot12 * y1n
            y2n = y2p / (torch.norm(y2p, p=2, dim=-1, keepdim=True) + eps)
            y3b = torch.cross(y1n, y2n, dim=-1)
            Rb = torch.stack([y1n, y2n, y3b], dim=-1)
            R_list.append(Rb)

        R_pred = torch.stack(R_list, dim=0).to(device)
        return R_pred

    def to_device(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return self.to(device)

