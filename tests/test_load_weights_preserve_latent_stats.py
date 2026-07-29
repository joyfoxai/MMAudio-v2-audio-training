import unittest

import torch

from mmaudio.model.networks import small_16k


class LoadWeightsPreserveLatentStatsTest(unittest.TestCase):

    def test_preserves_existing_latent_stats_when_requested(self):
        original_mean = torch.full((20,), 1.5)
        original_std = torch.full((20,), 2.5)
        network = small_16k(latent_mean=original_mean, latent_std=original_std)

        source_state = {key: value.clone() for key, value in network.state_dict().items()}
        source_state["latent_mean"] = torch.full_like(source_state["latent_mean"], -3.0)
        source_state["latent_std"] = torch.full_like(source_state["latent_std"], 4.0)

        network.load_weights(source_state, preserve_latent_stats=True)

        torch.testing.assert_close(network.latent_mean, original_mean.view(1, 1, -1))
        torch.testing.assert_close(network.latent_std, original_std.view(1, 1, -1))


if __name__ == "__main__":
    unittest.main()
