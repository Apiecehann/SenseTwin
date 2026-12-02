# Simulation Entry

Higher layers ask simulation to install or verify a runtime, resolve an upstream backend symbol, apply process-wide physics settings, construct a Stage, or provide a Newton/Warp/OVRTX behavior.

Installation requests are validated by the installer and capability checker. Physics configuration requests identify a preset and required sampling margin. Backend requests use the lazy symbol seam rather than importing third-party packages throughout the repository.
