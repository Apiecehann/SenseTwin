#!/bin/sh
# The runtime plant: the gains it ended up holding, the scripted arm's weightlessness, the servo lead, reset, and the
# controller's gravity model against the load the plant is holding at rest.
#
# It has to be a runtime measurement - a config test cannot see a flag the physics manager dropped. `--self-test` is
# written out as the value this run does not take: it builds the *weightless* arm carrying its weight after all, to prove
# that check fails when it should, and is a check on the check rather than on the plant. `--settle` is written out as the
# default it is (the reset event settles the arm), `--variant task` is the arm this task ships, and `--num-envs 1` is
# enough because the question is what the plant holds and not what differs between worlds.
python tools/diag_robot_plant.py --variant task --num-envs 1 --no-self-test --settle
