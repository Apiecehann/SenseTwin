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
        "e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4",
        "f3868bf0f50c320c8e1c92a60ddb84cd19ee8eef25597df9c2c717621360373a",
        32574106,
    ),
    Source(
        "cuRobo", "thrid-party/curobo", "NVlabs/curobo",
        "78fd485fa82d9b9a063fb4985e371814587e666a",
        "12e747e6ac31740ed6aabeafa0ec225157f7be804b5e05b0bfe0a2e89cded9e3",
        68973327, "0.8.0.post1.dev43",
    ),
)
