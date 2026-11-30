"""The denoiser configuration: one block's shape, as a statement rather than an object.

`DenoiserCfg` is the tier's vocabulary: the fields every block reads, the ones it states as unused, and the rules
that relate two of them. It is what a checkpoint stores and what names the block to build, and it is separate
from the blocks because a configuration is compared and round-tripped through JSON where a live module is not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from sensetwin.learning.policies.denoisers_blocks import DENOISERS


@dataclass(frozen=True, slots=True)
class DenoiserCfg:
    """One denoiser's shape, as a statement rather than an object.

    A configuration and not a module, for the same reason :class:`policy.encoders.EncoderCfg` is: it is stored in a
    checkpoint, compared, and round-tripped through JSON, none of which a live ``nn.Module`` can do. The block is built
    from this by :func:`build_denoiser` when a model is built.

    The fields are the tier's vocabulary rather than one block's: a block reads the ones it uses and states the rest as
    unused, and the rules that relate two of them (a window is odd, a horizon halves into a pyramid, a width divides into
    heads) are checked where that block is built — the same place an encoder block checks its own
    (:class:`policy.encoders.ResNetEncoder`).

    Attributes:
        name: Which block: a registered name (:func:`denoiser_names`) or ``module.path:Attribute`` for a user's own.
        width: The width the block computes in [-]: the U-Net's first level, whose deeper levels are its doubles, or a
            transformer's token width. Also the width a sensed input is projected to, because the condition vector is what
            every block is conditioned on (:meth:`policy.diffusion.DiffusionConfig.condition_dim`).
        depth: How deep the mixing goes [-]: a U-Net's down and up levels, or a transformer's blocks.
        kernel_size: The window a block that convolves states [-]; odd, so that a convolution keeps the length it was
            given. The published U-Net's window is 5.
        n_groups: Groups per group normalisation in a block that normalises by group [-]; every level's width divides by
            it. The published U-Net's value is 8.
        heads: Attention heads in a block that attends [-]; the width divides by it.
        options: Extra keyword arguments handed to the block's own constructor, as key/value pairs — for a user's own
            block, since neither block that ships takes one.
    """

    name: str = "unet"
    width: int = 256
    depth: int = 3
    kernel_size: int = 5
    n_groups: int = 8
    heads: int = 8
    options: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError(
                f"a denoiser names its block: a registered name ({sorted(DENOISERS)}) or 'module.path:Attribute'"
            )
        for field in ("width", "depth", "kernel_size", "n_groups", "heads"):
            if int(getattr(self, field)) < 1:
                raise ValueError(f"a denoiser's {field} is positive; got {getattr(self, field)}")
        # `options` arrives either as a mapping (a Python caller, which is the readable form) or as the pairs a config
        # file and a checkpoint round-trip as, exactly as `EncoderCfg.options` does.
        normalised = tuple(sorted((str(key), value) for key, value in dict(self.options).items()))
        for key, _ in normalised:
            if not key:
                raise ValueError(f"a denoiser option needs a name; got {dict(self.options)!r}")
        object.__setattr__(self, "options", normalised)

    def option_map(self) -> dict[str, Any]:
        """Returns :attr:`options` as a dictionary.

        Returns:
            One entry per option, in the order they are stored.
        """
        return {key: value for key, value in self.options}

    def describe(self) -> str:
        """Returns one line naming what this denoiser is, for a run record or a log.

        Returns:
            ``name:WIDTHxDEPTH`` plus the fields that are not the tier's own defaults, e.g. ``unet:256x3``,
            ``vit:256x8[heads=4]`` or ``unet:64x3[kernel=3, groups=4]``, and every option a user's block stated. The
            width and the depth are the head of the line and are not repeated among the flags.
        """
        base = DenoiserCfg(name=str(self.name))
        flags = [
            f"{label}={int(value)}"
            for label, value, default in (
                ("kernel", self.kernel_size, base.kernel_size),
                ("groups", self.n_groups, base.n_groups),
                ("heads", self.heads, base.heads),
            )
            if int(value) != int(default)
        ]
        flags.extend(f"{key}={value}" for key, value in self.options)
        return f"{self.name}:{int(self.width)}x{int(self.depth)}" + (f"[{', '.join(flags)}]" if flags else "")

    def level_widths(self) -> tuple[int, ...]:
        """Returns the level pyramid a block that convolves reads [-], the shallowest first.

        ``width`` and its doubles, which is what makes three levels of 256 the published ``down_dims`` (256, 512, 1024);
        a block that does not mix through levels does not call this.
        """
        return tuple(int(self.width) * 2**index for index in range(int(self.depth)))

    def to_dict(self) -> dict[str, Any]:
        """Returns the configuration as a JSON-able dictionary.

        Returns:
            One entry per field, with ``options`` as an object.
        """
        return {
            "name": self.name,
            "width": int(self.width),
            "depth": int(self.depth),
            "kernel_size": int(self.kernel_size),
            "n_groups": int(self.n_groups),
            "heads": int(self.heads),
            "options": self.option_map(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DenoiserCfg":
        """Rebuilds a configuration from :meth:`to_dict` output.

        Args:
            payload: The stored configuration.

        Returns:
            The configuration.
        """
        return cls(
            name=str(payload.get("name", "unet")),
            width=int(payload.get("width", 256)),
            depth=int(payload.get("depth", 3)),
            kernel_size=int(payload.get("kernel_size", 5)),
            n_groups=int(payload.get("n_groups", 8)),
            heads=int(payload.get("heads", 8)),
            options=dict(payload.get("options", {})),
        )
