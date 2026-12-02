# Configuration

Configuration turns YAML mappings into typed configuration objects without importing a task, model, or simulator implementation.

Source ownership lives in `sensetwin/config/`. The public entry point is `build`; `read_settings` is the lightweight parser and `settle` types constructor arguments.

The module has no dependency connection that needs an `entry.md` or `exit.md`; callers import its Python API directly.
