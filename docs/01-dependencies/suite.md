## 13. One process per worker, and which failure started the chain

`pytest.ini` runs the suite with `-n 2 --dist loadscope`, and the unit of parallelism is a **process** rather than a
thread because this stack keeps one live simulation per process. That is also what makes a red run hard to read: a scene
build that dies leaves the device, the USD stage and the warp capture in whatever state it died in, so every test *after
it in that process* fails too. Measured on this box: `tests/integration/test_vase_render.py` passes **5 of 5** in
**20.74 s** alone and errors **5 of 5** in **4.92 s** when a scene build has already failed in its process, dying on
`A prim already exists at path`. A whole run came back as **17 failed, 2462 passed, 5 skipped, 23 errors** in **572.61 s**
against a baseline of **2485 passed, 5 skipped**, and every one of those 40 failures and errors was in **one** worker.

### What the report says

`conftest.py` collects every report and prints, per process, **the first test that failed there** and what followed it.
The block below is one real run's, quoted whole:

```
[gw0] 40 failed or errored: 1 cause, then 39 after it in that process
  cause  tests/integration/test_camera_render.py::test_every_declared_view_renders_the_scene_its_mount_describes
         setup: tasks.env.TaskSpecError: [OSL-TASK-004] task 'OSL-MoveCup-Franka-Warp-Play-v0' requires c...  (tasks/env.py:176)
  after  39 in 3 kinds of failure:
       7x  tasks.env.TaskSpecError: [OSL-TASK-004] task '...' requires c...  (tasks/env.py:176)
           first: tests/integration/test_camera_render.py::test_the_wrist_centre_ray_lands_where_the_mounts_geometry_says
      31x  ValueError: A prim already exists at path: '/World/envs/env_0/Table'.  (shapes/shapes.py:287)
           first: tests/integration/test_sky_render.py::test_the_ball_is_one_shape_of_the_built_model
       1x  RuntimeError: hydroelastic: no colliding shape belongs to a body matching ['panda_rightfi...  (deps/newton_contact_shapes.py:76)
           first: tests/deps/test_newton_contact_stiffness.py::test_bind_contact_stiffness_fires_once_and_removes_itself
[gw1] no failure
```

Five decisions in it, and each is a thing the raw failure list cannot show:

* **The cause is the first failure of the process, and the report says that is all it is.** A process that has already
  failed is not a clean measurement of anything after it, which is why the *order* is the evidence and the *count* is
  not. The report states that in as many words rather than implying a diagnosis it cannot make — including the one hole
  in it: the first failure **reported** is not necessarily the first damage, since a test that broke its process and
  still passed is invisible to this.
* **Failures that share a message and a site are one line.** Twelve tests that died on one `A prim already exists` are
  one fact about the process, and printing them as twelve lines is what hides the one line that matters. The run above
  is **40** failures in **3** kinds.
* **A process that never failed is named.** The damage of a red run in this suite lands in one worker and leaves the other
  clean, and that is the difference between a poisoned process and a broken repository: `[gw1] no failure` beside `[gw0]`
  with forty is the whole diagnosis, and a list of failures cannot state it.
* **A process whose single failure nothing followed is stated as such.** Which failures are *not* part of a chain is half
  of what a reader is working out.
* **A test is one failure however many reports it writes.** A fixture that fails in `setup` writes a second report when
  its teardown unwinds, and counting it twice would put a phantom at the head of a chain.

It is printed only when some process followed a failure, so a green run and a run of independent single failures add
nothing. The two hooks live in `conftest.py` — `pytest_runtest_logreport` collects and `pytest_terminal_summary` prints —
because the suite has one runner and this is a hook on it. Under xdist both run on the controller, where each report
carries its own worker's id, and in a worker or under `-n 0` there is one process and the id is its pid. A worker's own
summary is suppressed: its output is relayed by the controller, so printing there would state each worker's half twice.

The block lands **under the failure tracebacks and above pytest's short summary**, which is the terminal reporter's own
doing rather than an ordering this asks for: it prints the failures *before* calling the hook and the short summary after
every implementation has returned (`_pytest.terminal`). And it is **ASCII**, because this box's console is cp1252 and a
report that cannot be written is a report a reader does not get.

### Where it is checked

`tests/test_failure_chain.py` builds failures and renders the summary from them, so the words and the grouping are pinned
without a red run: the cause is named before what followed it, one message is one line, a sole failure and a clean worker
are each told apart from a chain, a two-phase report is one failure, and a worker prints nothing. `pytest.ini` states the
same schedule from the runner's side, and §12 the window that a scene build is sensitive to.
