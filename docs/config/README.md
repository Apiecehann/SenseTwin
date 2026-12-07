# Configuration

Configuration turns YAML mappings into typed configuration objects: it describes blocks, values and defaults, and knows nothing of the code that will run with them.

Source ownership lives in `sensetwin/config/`. The public entry point is `build`; `read_settings` is the lightweight parser and `settle` types constructor arguments.

Callers import the typed configuration API directly; the module has no live dependency connection.
