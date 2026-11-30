"""Opt-in measured force group; no tactile implementation is modified."""
from deps import ObservationGroupCfg, ObservationTermCfg, configclass
from tasks.mdp.force import contact_vectors, contact_validity


@configclass
class ForceObsCfg(ObservationGroupCfg):
    contact = ObservationTermCfg(func=contact_vectors)

    valid = ObservationTermCfg(func=contact_validity)
