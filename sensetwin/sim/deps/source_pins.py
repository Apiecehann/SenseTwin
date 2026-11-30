"""Fixed upstream sources for the current installation review (docs/01-dependencies §9)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    name: str
    path: str
    repository: str
    revision: str
    sha256: str
    size: int
    build_version: str = ""

    @property
    def url(self) -> str:
        return f"https://codeload.github.com/{self.repository}/zip/{self.revision}"


# IsaacLab matches the package versions recorded in §2. The original Windows SHA
# was not recorded: this is a reproducible review baseline, not its proven identity.
# cuRobo's revision and build version were recorded in §9.
SOURCES = (
    Source(
        "IsaacLab", "thrid-party/IsaacLab", "isaac-sim/IsaacLab",
        "354168560f6fd25a3983126fab05f632d858c5d1",
        "9be539e94772294dd5b598f8c34243b1d0226bd4d0defa5db2555d061d120002",
        47902959,
    ),
    Source(
        "cuRobo", "thrid-party/curobo", "NVlabs/curobo",
        "78fd485fa82d9b9a063fb4985e371814587e666a",
        "12e747e6ac31740ed6aabeafa0ec225157f7be804b5e05b0bfe0a2e89cded9e3",
        68973327, "0.8.0.post1.dev43",
    ),
)
