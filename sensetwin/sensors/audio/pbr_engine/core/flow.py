"""Control-flow signals shared by the staged physics pipelines."""
from __future__ import annotations


class StageFinished(BaseException):
    """Carry a finished result out of a stage function.

    A stage holds the tail of a staged computation, so an early ``return``
    becomes a raised signal that the coordinator turns back into a return.
    Deriving from ``BaseException`` keeps unrelated ``except Exception``
    handlers inside the physics code from swallowing the signal.
    """

    def __init__(self, result):
        super().__init__("stage finished")
        self.result = result
