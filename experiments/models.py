"""Classifier adapters, token layouts and FFN output projections for neuron repair."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.swin_transformer import (
    ShiftedWindowAttention,
    SwinTransformer,
    SwinTransformerBlock,
)
from torchvision.models.vision_transformer import VisionTransformer

from atpatch import patch_columns


def last_linear(module):
    return [layer for layer in module.modules() if isinstance(layer, nn.Linear)][-1]


class ViT(VisionTransformer):
    def __init__(self):
        super().__init__(
            image_size=28,
            patch_size=7,
            num_layers=3,
            num_heads=8,
            hidden_dim=64,
            mlp_dim=2048,
            dropout=0.1,
            num_classes=10,
        )
        self.conv_proj = nn.Conv2d(1, self.hidden_dim, self.patch_size, stride=self.patch_size)

    def columns(self, mask):
        return [patch_columns(mask, self.patch_size)] * len(self.encoder.layers)

    def projections(self):
        return [last_linear(block.mlp) for block in self.encoder.layers]


class RasterAttention(ShiftedWindowAttention):
    """Express shifted windows in image coordinates so each key has a stable index.

    The small 4x4 and 2x2 grids need no padding. The visible neighborhoods and
    relative position biases are those of the packed torchvision operation.
    """

    def __init__(self, *args, side, **kwargs):
        super().__init__(*args, **kwargs)
        window = torch.tensor(self.window_size)
        shift = torch.tensor(self.shift_size)
        shift[window >= side] = 0
        coords = torch.cartesian_prod(torch.arange(side), torch.arange(side))
        groups = (coords - shift) // window
        visible = (groups[:, None] == groups[None]).all(-1)
        relative = coords[:, None] - coords[None] + window - 1
        index = relative[..., 0] * (2 * window[1] - 1) + relative[..., 1]
        self.register_buffer("visible", visible, persistent=False)
        self.register_buffer("index", index.masked_fill(~visible, 0), persistent=False)

    def forward(self, x):
        b, h, w, d = x.shape
        q, k, v = self.qkv(x).view(b, h * w, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        bias = self.relative_position_bias_table[self.index].permute(2, 0, 1)
        bias = bias.masked_fill(~self.visible, -torch.inf)
        p = self.attention_dropout if self.training else 0.0
        value = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=p)
        return F.dropout(
            self.proj(value.transpose(1, 2).reshape_as(x)), self.dropout, self.training
        )


class Swin(SwinTransformer):
    def __init__(self):
        def block(dim, *args, **kwargs):
            # Each merge halves the side length while doubling the channel count.
            attention = partial(RasterAttention, side=4 * 64 // dim)
            return SwinTransformerBlock(dim, *args, attn_layer=attention, **kwargs)

        super().__init__(
            patch_size=[7, 7],
            embed_dim=64,
            depths=[2, 1],
            num_heads=[8, 8],
            window_size=[2, 2],
            dropout=0.1,
            num_classes=10,
            block=block,
        )
        self.features[0][0] = nn.Conv2d(1, 64, 7, stride=7)

    def columns(self, mask):
        return [patch_columns(mask, s, prefix=0) for s in (7, 7, 14)]

    def projections(self):
        return [last_linear(m.mlp) for m in self.modules() if isinstance(m, SwinTransformerBlock)]


class T2TViT(nn.Module):
    def __init__(self):
        super().__init__()
        from vit_pytorch.t2t import T2TViT as Backbone

        self.register_buffer("mean", torch.tensor([0.4914, 0.4822, 0.4465])[:, None, None])
        self.register_buffer("std", torch.tensor([0.2023, 0.1994, 0.2010])[:, None, None])
        # Keep an 8x8 patch grid on 32x32 inputs. Two stride-one convolutions
        # supply local color and edge features before the overlapping splits.
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
        )
        self.network = Backbone(
            image_size=32,
            num_classes=10,
            channels=16,
            t2t_layers=((3, 2), (3, 2)),
            dim=192,
            depth=6,
            heads=6,
            dim_head=32,
            mlp_dim=384,
            dropout=0.1,
        )

    def forward(self, x):
        return self.network(self.stem((x - self.mean) / self.std))

    def columns(self, mask):
        # Use the actual receptive fields of every soft split, including overlap.
        grid = mask.float().amax(0, keepdim=True)
        grid = F.max_pool2d(grid, 5, 1, 2)
        masks = []
        for module in self.network.to_patch_embedding:
            if isinstance(module, nn.Unfold):
                grid = F.max_pool2d(grid, module.kernel_size, module.stride, module.padding)
                masks.append(grid.flatten() > 0)
        final = F.pad(masks.pop(), (1, 0))
        return masks + [final] * len(self.network.transformer.layers)

    def projections(self):
        from vit_pytorch.vit import FeedForward

        return [last_linear(m) for m in self.network.modules() if isinstance(m, FeedForward)]


class CategoryEmbedding(nn.Module):
    """Keep integer lookups exact and supply within-field gradients to ADF."""

    def __init__(self, embedding, sizes):
        super().__init__()
        self.embedding = embedding
        self.register_buffer(
            "end", torch.tensor(sizes).cumsum(0) + embedding.num_embeddings - sum(sizes) - 1
        )

    def forward(self, ids):
        lower = ids.long()
        if not ids.requires_grad:
            return self.embedding(lower)
        upper = torch.minimum(lower + 1, self.end)
        return torch.lerp(self.embedding(lower), self.embedding(upper), (ids - lower).unsqueeze(-1))


class TableClassifier(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        import tab_transformer_pytorch as tab

        self.categorical = [i for i, size in enumerate(sizes) if size]
        self.numeric = [i for i, size in enumerate(sizes) if not size]
        categories = tuple(sizes[i] for i in self.categorical)
        self.network = getattr(tab, self.architecture)(
            categories=categories,
            num_continuous=len(self.numeric),
            dim=32,
            depth=3,
            heads=8,
            dim_head=4,
            dim_out=2,
            ff_dropout=0.1,
            attn_dropout=0.1,
        )
        lookup = getattr(self.network, self.lookup)
        setattr(self.network, self.lookup, CategoryEmbedding(lookup, categories))

    def forward(self, x):
        return self.network(x[:, self.categorical], x[:, self.numeric])

    def projections(self):
        return [last_linear(ff) for _, ff in self.network.transformer.layers]


class TabTransformer(TableClassifier):
    architecture = "TabTransformer"
    lookup = "category_embed"

    def layout(self, attribute):
        return self.categorical.index(attribute), len(self.categorical)


class FTTransformer(TableClassifier):
    architecture = "FTTransformer"
    lookup = "categorical_embeds"

    def layout(self, attribute):
        fields = self.categorical + self.numeric
        return 1 + fields.index(attribute), 1 + len(fields)


class TaBERT(nn.Module):
    """Single-row TaBERT adaptation with a BERT encoder and typed cell values."""

    def __init__(self, sizes):
        super().__init__()
        from transformers import BertConfig, BertForSequenceClassification

        self.sizes = sizes
        self.fields = nn.ModuleList(nn.Embedding(n, 32) if n else nn.Linear(1, 32) for n in sizes)
        # Empty text context, then "column | type | value [SEP]" for each cell.
        # Each column name and cell value has one token in the task vocabulary.
        pad, cls, sep, bar, number, category = range(6)
        template = [cls, sep]
        for i, size in enumerate(sizes):
            template.extend((6 + i, bar, category if size else number, bar, pad, sep))
        self.register_buffer("template", torch.tensor(template))
        self.register_buffer("segments", torch.tensor([0, 0] + [1] * (len(template) - 2)))
        config = BertConfig(
            vocab_size=6 + len(sizes),
            hidden_size=32,
            num_hidden_layers=3,
            num_attention_heads=8,
            intermediate_size=128,
            num_labels=2,
            max_position_embeddings=len(template),
        )
        config._attn_implementation = "eager"
        self.network = BertForSequenceClassification(config)

    def layout(self, attribute):
        return 6 + 6 * attribute, len(self.template)

    def encode_row(self, x):
        values = []
        for column, embed, size in zip(x.unbind(1), self.fields, self.sizes):
            if size:
                lower = column.long()
                upper = (lower + 1).clamp(max=size - 1)
                values.append(torch.lerp(embed(lower), embed(upper), (column - lower)[:, None]))
            else:
                values.append(embed(column[:, None]))
        row = self.network.get_input_embeddings()(self.template.expand(len(x), -1))
        row[:, 6::6] = torch.stack(values, 1)
        return row

    def forward(self, x):
        return self.network(
            inputs_embeds=self.encode_row(x), token_type_ids=self.segments.expand(len(x), -1)
        ).logits

    def projections(self):
        return [layer.output.dense for layer in self.network.bert.encoder.layer]


MODELS = {
    "mnist": ViT,
    "fashion": Swin,
    "cifar10": T2TViT,
    "census": TabTransformer,
    "compas": TaBERT,
    "bank": FTTransformer,
}
