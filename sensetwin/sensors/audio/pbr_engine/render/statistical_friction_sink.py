"""PCM-per-window sink for the statistical friction renderer."""


class StatisticalFrictionSink:
    """PCM-per-window sink implementing the friction stream sink contract."""

    def __init__(self, renderer, pcm):
        self.renderer = renderer
        self.pcm = pcm
        self.chunks_written = 0

    def write_chunk(self, chunk):
        self.renderer.render_chunk(chunk, self.pcm)
        self.chunks_written += 1
        return self.pcm

    def write_window(self, window, chunks):
        self.renderer.render_window(window, chunks, self.pcm)
        return self.pcm
