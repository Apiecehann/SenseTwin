"""Opt-in measured force group; no tactile implementation is modified."""
from sensetwin.sim.backends import ObservationGroupCfg, ObservationTermCfg, configclass
from sensetwin.envs.mdp.force import contact_vectors, contact_validity


@configclass
class ForceObsCfg(ObservationGroupCfg):
    contact = ObservationTermCfg(func=contact_vectors)

    valid = ObservationTermCfg(func=contact_validity)
