"""Data export: recorded episodes become a training dataset, through three independently chosen layers.

::

    episodes (numpy arrays)  ->  space (joint | ee)  ->  representation (absolute | relative | delta)
                             ->  format (hdf5 | lerobot | zarr)

The three are separate on purpose and combine freely: the space decides *which numbers describe the robot*, the
representation decides *what each action is written relative to*, and the format decides *which file they land in*.
Nothing crosses: a writer never sees a representation, a representation never sees a file, and the space layer knows
neither.

Every combination is measured as it is built. ``build_dataset`` decodes its own coding and writes the residual into the
metadata, so each dataset carries the price of its own representation - float32 rounding for ``relative``, and a sum
that grows with the episode for ``delta``.

The same three layers are read back by :mod:`export.readers`: ``read_dataset`` returns the container ``write_dataset``
took, so a training script speaks the exporter's vocabulary - channel names, space, representation - instead of one
file format's.
"""

from sensetwin.learning.export.dataset import Dataset, Row, build_dataset
from sensetwin.learning.export.episode import ArmSpec, Episode, ExportError, ObservationBlock, RobotSpec
from sensetwin.learning.export.interfaces import DatasetReader, DatasetWriter
from sensetwin.learning.export.readers import READERS, read_dataset, read_manifest, reader_for, sniff
from sensetwin.learning.export.representations import ActionRepresentation, CodedActions, code, decode
from sensetwin.learning.export.spaces import ActionSpace, Block, ChannelKind, ChannelLayout, Channels, build_channels
from sensetwin.learning.export.writers import WRITERS, write_dataset, writer_for

__all__ = [
    "READERS",
    "WRITERS",
    "ActionRepresentation",
    "ActionSpace",
    "ArmSpec",
    "Block",
    "ChannelKind",
    "ChannelLayout",
    "Channels",
    "CodedActions",
    "Dataset",
    "DatasetReader",
    "DatasetWriter",
    "Episode",
    "ExportError",
    "ObservationBlock",
    "RobotSpec",
    "Row",
    "build_channels",
    "build_dataset",
    "code",
    "decode",
    "read_dataset",
    "read_manifest",
    "reader_for",
    "sniff",
    "write_dataset",
    "writer_for",
]
