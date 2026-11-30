"""The ACT network: the encoders, the transformer and the action head, and the chunk they answer.

`ACT` is the ``nn.Module`` a configuration describes — one encoder per sensed input, the CVAE encoder that infers
the latent from a demonstrated chunk during training, and the decoder whose every layer predicts the chunk. The
layers it is assembled from are :mod:`policy.act_transformer`, its loss :mod:`policy.act_loss`, and the policy
that makes it driveable is :mod:`policy.act_policy`.
"""

from __future__ import annotations

from typing import Mapping

import torch
from torch import nn

from sensetwin.learning.policies.act_config import ACTConfig
from sensetwin.learning.policies.act_loss import reparametrize
from sensetwin.learning.policies.act_transformer import _Transformer, _sinusoid_table
from sensetwin.learning.policies.encoders import build_encoder, sensed_arrays


# ---------------------------------------------------------------------------- ACT


class ACT(nn.Module):
    """The network: an observation and an optional frame tensor in, a chunk per decoder layer out.

    Args:
        config: The architecture's shape.
        load_pretrained: Whether an encoder configured to start pretrained may fetch its weights. ``False`` builds the
            same architecture with random ones, which is what loading a checkpoint wants: the file carries every weight,
            so a download would be overwritten and an offline evaluation would need the network
            (:func:`policy.checkpoint.load_policy`).
    """

    def __init__(self, config: ACTConfig, *, load_pretrained: bool = True) -> None:
        super().__init__()
        self.config = config
        hidden = int(config.hidden_dim)
        self.transformer = _Transformer(config)
        self.action_head = nn.Linear(hidden, config.action_dim)
        self.is_pad_head = nn.Linear(hidden, 1)
        self.query_embed = nn.Embedding(config.chunk_size, hidden)
        self.input_proj_observation = nn.Linear(config.observation_dim, hidden)
        self.additional_pos_embed = nn.Embedding(2, hidden)
        self.cls_embed = nn.Embedding(1, hidden)
        self.encoder_action_proj = nn.Linear(config.action_dim, hidden)
        self.encoder_observation_proj = nn.Linear(config.observation_dim, hidden)
        self.latent_proj = nn.Linear(hidden, config.latent_dim * 2)
        self.latent_out_proj = nn.Linear(config.latent_dim, hidden)
        # [CLS], the observation, then the action chunk: the CVAE's own three blocks of tokens.
        self.register_buffer("pos_table", _sinusoid_table(2 + config.chunk_size, hidden))
        # One encoder per sensed input, in the sensor side's own order (the camera group's inputs first): what each
        # input's array is read through (policy.encoders). `config.effective_encoders()` is one per input whatever the
        # configuration said, so a camera read through the default ResNet and a camera read through a pretrained ViT are
        # the same list here.
        self.encoders = (
            nn.ModuleList(
                [build_encoder(entry, hidden, load_pretrained=load_pretrained) for entry in config.effective_encoders()]
            )
            if config.sensors.has_sensors
            else None
        )
        self._token_counts: tuple[int, ...] = ()
        """Tokens each sensed input's encoder put into the memory at the last forward pass [-].

        Recorded rather than assumed, because two inputs need not emit the same number of cells: a ResNet at one
        resolution and a ViT at another do not, and the attention split has to know where one input's tokens stop.
        """
        self._token_grids: tuple[tuple[int, int] | None, ...] = ()
        """The feature map each camera's tokens are the flattening of, at the same pass [-].

        ``None`` for a camera whose encoder emits a sequence rather than a grid. Kept beside the counts because a count
        alone does not say how a cell sits in a picture, and a map put on the wrong grid is a wrong map
        (:meth:`camera_attention`).
        """

    @property
    def chunk_size(self) -> int:
        """Actions the model answers per call [-]. """
        return int(self.config.chunk_size)

    @property
    def capture_attention(self) -> bool:
        """Whether the decoder keeps its cross-attention weights [-]. Off unless a run asks for them."""
        return bool(self.transformer.decoder.capture_attention)

    @capture_attention.setter
    def capture_attention(self, enabled: bool) -> None:
        self.transformer.decoder.capture_attention = bool(enabled)

    def attention_groups(self) -> tuple[str, ...]:
        """Returns the parts of the decoder's memory, in the order they sit along its key axis.

        The memory is two single tokens — the CVAE's latent and the projected observation — followed by one token per
        sensed input's feature cells (`_memory`). So every *world* a plan can attend to is known from the configuration
        alone: the two tokens, then one group per input. That is what lets a run declare the channel *before* the first
        forward pass, when no attention exists yet, and it is the only granularity at which the sum over the key axis
        means something — a share of the plan's attention, not a weight for one cell of a feature map.

        A camera view is named ``camera:wrist``, which is the group's own name and not a special case: an input in any
        other sensed group is named the same way (:meth:`policy.encoders.EncoderCfg.qualified`).

        Returns:
            Group names, ``2 + the sensed inputs`` of them.
        """
        sensed = (f"{entry.group}:{entry.source}" for entry in self.config.sensors.effective_encoders())
        return ("latent", "observation", *sensed)

    def attention_shares(self) -> dict[str, float] | None:
        """Returns how much of the last chunk's attention each memory group took.

        The mean over heads and over the chunk's queries, summed over each group's tokens, so the shares are shares: they
        add up to about one across the groups, and a run that looked mostly at the images says so with a number. Captured
        only when :attr:`capture_attention` is on (`runtime.diagnostics`), and only meaningful after a forward pass —
        ``None`` before one.

        Returns:
            Group name to its share [-], or ``None`` when nothing has been captured. A model with no cameras answers two
            shares — the latent and the observation — which is still a plan saying where it looked.

        Raises:
            ValueError: If the memory's token count is not the ``2 + the encoders' own cells`` the layout implies, which
                would mean the shares were being read off a sequence this method does not describe. Two cameras need not
                emit the same number of tokens — a ResNet at one resolution and a ViT at another do not — so the split is
                read against the counts the last forward pass recorded (:attr:`_token_counts`) rather than against an
                equal division, which would silently mis-attribute every token of the second camera.
        """
        weights = self.transformer.decoder.cross_attention()
        if weights is None:
            return None
        groups = self.attention_groups()
        tokens = int(weights.shape[-1])
        entries = self.config.sensors.effective_encoders()
        counts = list(self._token_counts)
        if not entries:
            cells: list[int] = []
        elif len(counts) != len(entries) or any(count < 1 for count in counts):
            raise ValueError(
                f"the memory of the {len(entries)} sensed input(s) is not known: the last forward pass recorded "
                f"{counts} cells; the split is read against what the encoders emitted, so a model that has not run has "
                f"none"
            )
        else:
            cells = counts
        if tokens != 2 + sum(cells):
            raise ValueError(
                f"the decoder attended to {tokens} memory token(s), which is not 2 plus the encoders' {sum(cells)} "
                f"cell(s) {cells}; the shares would be read off a sequence this method does not describe"
            )
        sizes = [1, 1, *cells]
        # (batch, heads, queries, tokens) -> mean over heads and queries -> one weight per token -> summed per group.
        per_token = weights.float().mean(dim=(0, 1, 2))
        out: dict[str, float] = {}
        start = 0
        for name, size in zip(groups, sizes, strict=True):
            out[name] = float(per_token[start : start + size].sum())
            start += size
        return out

    def camera_attention(self) -> tuple[torch.Tensor, ...] | None:
        """Returns each camera's share of the last chunk's attention as a map over that camera's own feature grid.

        What :meth:`attention_shares` says in one number per sensor, said in one number per **cell**: the two tokens the
        CVAE and the observation occupy are dropped, one camera's own slice of the key axis is reshaped onto the
        ``(height, width)`` its encoder reported, and what is left is a coarse map of where the plan looked. It is
        *coarse* and the honest description of it stops there — a ResNet at 270x480 emits a 9x15 grid, so one cell is
        30x32 pixels of the picture, and the map says which of those regions the decoder attended to rather than which
        pixel decided the answer. :mod:`policy.attribution` is the per-pixel tool, and the two are different questions.

        The keys' weights are averaged over the decoder layers (every layer's output is supervised, so the stack has no
        single decision layer — see :meth:`_Decoder.cross_attention`), over the heads and over the chunk's queries, and
        the result keeps the **batch**, unlike :meth:`attention_shares`: a share of the whole batch's attention is a
        property of a run, and a map over 20 worlds averaged together is a map of none of them.

        Returns:
            One ``(batch, height, width)`` tensor per camera, in the configuration's camera order, or ``None`` when
            nothing has been captured.

        Raises:
            ValueError: If nothing has been captured, if the last pass's memory is not the ``2 + the encoders' cells``
                this layout implies, or if a camera's encoder emitted tokens that are not a grid — each naming what it
                found, because a cell put in the wrong place is a map that looks like an answer.
        """
        weights = self.transformer.decoder.cross_attention()
        if weights is None:
            return None
        cameras = len(self.config.cameras)
        entries = self.config.sensors.effective_encoders()
        # The camera group's inputs are the first `cameras` encoders (`SensorsCfg.effective_encoders`), so the camera
        # slices of the key axis are the first `cameras` counts either way.
        counts = list(self._token_counts[:cameras])
        grids = list(self._token_grids[:cameras])
        if len(self._token_counts) != len(entries):
            raise ValueError(
                f"the model reads {len(entries)} sensed input(s) and its last forward pass recorded "
                f"{len(self._token_counts)} cell count(s); a map is read against what the encoders emitted, so a model "
                f"that has not run has none"
            )
        if len(counts) != cameras or len(grids) != cameras:
            raise ValueError(
                f"the model reads {cameras} camera(s) and its last forward pass recorded {counts} cell(s) on {grids}; "
                f"a map is read against what the encoders emitted, so a model that has not run has none"
            )
        tokens = int(weights.shape[-1])
        if tokens != 2 + sum(counts):
            raise ValueError(
                f"the decoder attended to {tokens} memory token(s), which is not 2 plus the encoders' {sum(counts)} "
                f"cell(s) {counts}; a map would be read off a sequence this method does not describe"
            )
        batch = int(weights.shape[0])
        # (batch, heads, queries, tokens) -> mean over heads and queries -> one weight per token, per environment.
        per_token = weights.float().mean(dim=(1, 2))
        maps: list[torch.Tensor] = []
        start = 2
        for view, count, grid in zip(self.config.cameras, counts, grids, strict=True):
            if grid is None:
                raise ValueError(
                    f"camera {view!r} is read through an encoder that emits a token sequence rather than a feature map, "
                    f"so its {count} cell(s) have no grid to be laid out on; a per-pixel weight for that camera is "
                    f"policy.attribution's gradient, which needs no grid"
                )
            height, width = (int(size) for size in grid)
            if height * width != count:
                raise ValueError(
                    f"camera {view!r}'s encoder reported a {height}x{width} grid for {count} cell(s); the grid is what "
                    f"the cells are the row-major flattening of, so the two have to agree"
                )
            maps.append(per_token[:, start : start + count].reshape(batch, height, width))
            start += count
        return tuple(maps)

    def forward(
        self,
        observation: torch.Tensor,
        sensed: Mapping[str, torch.Tensor] | None = None,
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor | None, torch.Tensor | None]]:
        """Returns every decoder layer's chunk, the padding logits, and the CVAE's parameters.

        Args:
            observation: ``(batch, observation_dim)``, in the units the model was trained on.
            sensed: Observation group name to that group's array — the camera group's frames are the one this ACT reads
                today, ``(batch, len(cameras), height, width, channels)`` in the **renderer's own layout**, bytes or
                floats in ``[0, 1]``, because each camera's encoder prepares its own frames
                (`policy.encoders.EncoderBlock.prepare`). Required exactly when the configuration reads sensed groups.
            actions: ``(batch, chunk, action_dim)`` the demonstrated chunk, or ``None`` to sample from the prior.
                A chunk longer than ``chunk_size`` is cut to it, which is what ACT's own training loop does.
            is_pad: ``(batch, chunk)`` bool marking the padded tail of ``actions``; required with it.

        Returns:
            ``(prediction, is_pad_prediction, (mu, logvar))`` where the prediction is
            ``(decoder_layers, batch, chunk_size, action_dim)`` and ``mu``/``logvar`` are ``None`` at inference.

        Raises:
            ValueError: If the shapes do not belong together, naming both.
        """
        batch = int(observation.shape[0])
        if observation.shape[1] != self.config.observation_dim:
            raise ValueError(
                f"the model was built for {self.config.observation_dim} observation channels; got "
                f"{observation.shape[1]}"
            )
        arrays = sensed_arrays(sensed, self.config.sensors, batch=batch, named="this ACT")
        mu: torch.Tensor | None = None
        logvar: torch.Tensor | None = None
        if actions is None:
            if is_pad is not None:
                raise ValueError("is_pad marks a demonstrated chunk's padding, so it needs the chunk it describes")
            latent = torch.zeros((batch, self.config.latent_dim), dtype=torch.float32, device=observation.device)
        else:
            if is_pad is None:
                raise ValueError("a training chunk has to say which of its rows are padding")
            actions = actions[:, : self.config.chunk_size]
            is_pad = is_pad[:, : self.config.chunk_size]
            if actions.shape[0] != batch or actions.shape[2] != self.config.action_dim:
                raise ValueError(
                    f"a chunk is ({batch}, chunk, {self.config.action_dim}); got {tuple(actions.shape)}"
                )
            mu, logvar = self._encode(observation, actions, is_pad)
            latent = reparametrize(mu, logvar)
        memory, pos = self._memory(observation, arrays, latent)
        queries = self.query_embed.weight.unsqueeze(1).repeat(1, batch, 1)
        hidden = self.transformer.decoder(
            torch.zeros_like(queries), memory, pos=pos, query_pos=queries
        )
        # (layers, queries, batch, hidden) -> (layers, batch, queries, hidden)
        hidden = hidden.transpose(1, 2)
        return self.action_head(hidden), self.is_pad_head(hidden), (mu, logvar)

    def _encode(
        self, observation: torch.Tensor, actions: torch.Tensor, is_pad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the CVAE's posterior parameters for a demonstrated chunk.

        Args:
            observation: ``(batch, observation_dim)``.
            actions: ``(batch, chunk, action_dim)``.
            is_pad: ``(batch, chunk)`` bool.

        Returns:
            ``(mu, logvar)``, each ``(batch, latent_dim)``.
        """
        batch = int(observation.shape[0])
        cls = self.cls_embed.weight.unsqueeze(0).repeat(batch, 1, 1)
        proprio = self.encoder_observation_proj(observation).unsqueeze(1)
        embedded = self.encoder_action_proj(actions)
        tokens = torch.cat([cls, proprio, embedded], dim=1).permute(1, 0, 2)
        mask = torch.cat(
            [torch.zeros((batch, 2), dtype=torch.bool, device=is_pad.device), is_pad], dim=1
        )
        pos = self.pos_table[:, : tokens.shape[0]].permute(1, 0, 2)
        hidden = self.transformer.encoder(tokens, pos=pos, mask=mask)[0]
        latent = self.latent_proj(hidden)
        return latent[:, : self.config.latent_dim], latent[:, self.config.latent_dim :]

    def _memory(
        self, observation: torch.Tensor, arrays: Mapping[str, torch.Tensor], latent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the token sequence the decoder attends to, and its positional embedding.

        The sequence is the latent, then the observation, then each sensed input's own encoder's tokens: the first two are
        what a stock ``torch.nn.Transformer`` cannot express, since they are extra *tokens* rather than a positional bias.

        Each encoder is handed its own input's array *prepared by itself*
        (:meth:`policy.encoders.EncoderBlock.prepare`) and answers with a token sequence and the positional embedding, if
        any, that belongs to it. Inputs are read group by group — the camera group's first — and each array's second axis
        is the input's position inside its group, which is the order
        :meth:`policy.encoders.SensorsCfg.effective_encoders` lists them in. The counts are recorded as they are read,
        because a share of the attention is read per input and two inputs need not emit the same number of tokens — an
        encoder that emits none of its own position (a transformer, whose features already carry a learned one) gets
        zeros, which is a statement rather than a gap.

        Args:
            observation: ``(batch, observation_dim)``.
            arrays: Observation group name to that group's array, as :func:`policy.encoders.sensed_arrays` returned it;
                empty for a model that reads no sensed input.
            latent: ``(batch, latent_dim)``.

        Returns:
            ``(memory, pos)``, each ``(tokens, batch, hidden)``.
        """
        tokens = [
            self.latent_out_proj(latent).unsqueeze(0),
            self.input_proj_observation(observation).unsqueeze(0),
        ]
        batch = int(observation.shape[0])
        positions = [self.additional_pos_embed.weight[:, None, :].expand(2, batch, -1)]
        counts: list[int] = []
        grids: list[tuple[int, int] | None] = []
        if arrays and self.encoders is not None:
            entries = self.config.sensors.effective_encoders()
            read: dict[str, int] = {}
            for encoder, entry in zip(self.encoders, entries, strict=True):
                position = read.get(entry.group, 0)
                read[entry.group] = position + 1
                encoded = encoder(encoder.prepare(arrays[entry.group][:, position]))
                # (batch, tokens, hidden) -> (tokens, batch, hidden), which is the memory's layout.
                cells = encoded.features.permute(1, 0, 2)
                tokens.append(cells)
                counts.append(int(encoded.features.shape[1]))
                grids.append(encoded.grid)
                positions.append(
                    torch.zeros_like(cells) if encoded.pos is None else encoded.pos.permute(1, 0, 2)
                )
        self._token_counts = tuple(counts)
        self._token_grids = tuple(grids)
        return torch.cat(tokens, dim=0), torch.cat(positions, dim=0)
