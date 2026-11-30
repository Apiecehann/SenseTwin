"""Package markers for the test tree.

The test directory mirrors the module directories at the repository root (``tests/assets``, ``tests/logger``, ...).
There is no ``__init__.py``: pytest identifies each file by its basename, which keeps the run command dead simple
(``python -m pytest tests -q`` from the repository root).

``pytest.ini`` runs the suite in two worker processes (``-n 2``) and keeps one module's tests in one worker
(``--dist loadscope``), because "one live simulation per process" is this stack's rule rather than a preference and a
module-scoped scene is built once for the file. ``-n 0`` is the single-process run, which is what a one-file or
one-test invocation wants; ``-m "not slow"`` is the lane that builds no scene. The parallel run is what needs
``pytest-xdist`` (``uv pip install pytest-xdist``).

Two files are not in a module directory, because each states a rule about the repository rather than about one module:

* ``tests/test_module_boundaries.py`` scans the source tree for the ownership rules ``docs/README.md`` states — a camera
  and its frame are hardware's, a viewer watches and senses nothing, the observation group is a task's;
* ``tests/test_docs_citations.py`` checks that every ``docs/NN-name §X`` a file cites is a section the module states —
  a module being one file or a directory — and that a section number is stated by exactly one of the module's files.
  That is what makes the "retitle, never renumber" convention enforceable and a split document safe.

Both are ``ast``/text scans, so neither costs an environment or a GPU.
"""
