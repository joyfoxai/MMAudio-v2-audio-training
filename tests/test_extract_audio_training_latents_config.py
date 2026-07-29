import unittest

from training.extract_audio_training_latents import get_extraction_config


class ExtractAudioTrainingLatentsConfigTest(unittest.TestCase):

    def test_44k_mode_uses_44k_vae_and_sample_count(self):
        cfg = get_extraction_config("44k")

        self.assertEqual(cfg.sample_rate, 44_100)
        self.assertEqual(cfg.num_samples, 353_280)
        self.assertEqual(cfg.vae_ckpt, "./ext_weights/v1-44.pth")
        self.assertIsNone(cfg.vocoder_ckpt)

    def test_16k_mode_uses_16k_vae_and_vocoder(self):
        cfg = get_extraction_config("16k")

        self.assertEqual(cfg.sample_rate, 16_000)
        self.assertEqual(cfg.num_samples, 128_000)
        self.assertEqual(cfg.vae_ckpt, "./ext_weights/v1-16.pth")
        self.assertEqual(cfg.vocoder_ckpt, "./ext_weights/best_netG.pt")


if __name__ == "__main__":
    unittest.main()
