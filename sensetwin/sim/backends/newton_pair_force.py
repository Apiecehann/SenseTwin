"""Read solved rigid contact forces by shape identity, in N."""

import re
import torch
import warp as wp


class PairNormalForce:
    def __init__(self, manager, first, second, num_envs, device):
        self.manager, self.num_envs, self.device = manager, num_envs, device
        model = manager.get_model()
        self._layout = tuple(model.shape_label)
        self.first = torch.tensor(
            [any(word in label for word in first) for label in self._layout],
            device=device,
        )
        self.second = torch.tensor(
            [any(word in label for word in second) for label in self._layout],
            device=device,
        )
        worlds = [
            int(match.group(1))
            if (match := re.search(r"/env_(\d+)/", label))
            else -1
            for label in self._layout
        ]
        self._max_world = max(worlds, default=-1)
        self.world = torch.tensor(worlds, device=device, dtype=torch.long)
        if not self.first.any() or not self.second.any():
            raise ValueError("contact pair does not match the built scene")

    def read(self):
        contacts = solved_contacts(self.manager)
        count = min(
            int(contacts.rigid_contact_count.numpy()[0]),
            contacts.rigid_contact_max,
        )
        result = torch.zeros(self.num_envs, device=self.device)
        if not count:
            return result
        a = wp.to_torch(contacts.rigid_contact_shape0)[:count].long()
        b = wp.to_torch(contacts.rigid_contact_shape1)[:count].long()
        valid = (a >= 0) & (b >= 0)
        a, b = a.clamp(min=0), b.clamp(min=0)
        pair = valid & (
            (self.first[a] & self.second[b]) | (self.first[b] & self.second[a])
        )
        world = torch.where(self.first[a], self.world[a], self.world[b])
        pair &= world >= 0
        force = wp.to_torch(contacts.force)[:count, :3]
        normal = wp.to_torch(contacts.rigid_contact_normal)[:count]
        load = (force * normal).sum(-1).abs()
        result.scatter_add_(0, world[pair], load[pair])
        return result


_NATIVE_READ = PairNormalForce.read


def solved_contacts(manager):
    contacts = manager.get_contacts()
    if contacts.force is None:
        raise RuntimeError(
            "solved contact forces are required for audio interactions"
        )
    return contacts
