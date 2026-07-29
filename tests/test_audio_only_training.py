import unittest
from unittest.mock import Mock, patch

from omegaconf import OmegaConf

from mmaudio.data import data_setup


class AudioOnlyTrainingTest(unittest.TestCase):

    def test_training_dataset_uses_pet_audio_only(self):
        cfg = OmegaConf.create({
            "audio_only_train": True,
            "mini_train": False,
            "example_train": False,
            "batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "data": {
                "PetAudio": {
                    "tsv": "pet.tsv",
                    "memmap_dir": "pet",
                },
                "ExtractedVGG": {
                    "tsv": "vgg.tsv",
                    "memmap_dir": "vgg",
                },
            },
        })
        audio_dataset = Mock()
        audio_dataset.__len__ = Mock(return_value=4)

        with (
            patch.object(data_setup, "load_audio_data", return_value=audio_dataset) as load_audio,
            patch.object(data_setup, "load_vgg_data") as load_vgg,
            patch.object(data_setup, "construct_loader", return_value=("sampler", "loader")),
        ):
            dataset, sampler, loader = data_setup.setup_training_datasets(cfg)

        self.assertIs(dataset, audio_dataset)
        self.assertEqual(sampler, "sampler")
        self.assertEqual(loader, "loader")
        load_audio.assert_called_once_with(cfg, cfg.data.PetAudio)
        load_vgg.assert_not_called()

    def test_validation_dataset_uses_pet_audio_only(self):
        cfg = OmegaConf.create({
            "audio_only_train": True,
            "example_train": False,
            "batch_size": 2,
            "eval_batch_size": 1,
            "num_workers": 0,
            "pin_memory": False,
            "data": {
                "PetAudio": {
                    "tsv": "pet.tsv",
                    "memmap_dir": "pet",
                },
                "ExtractedVGG_val": {
                    "tsv": "vgg-val.tsv",
                    "memmap_dir": "vgg-val",
                },
            },
        })
        audio_dataset = Mock()
        audio_dataset.__len__ = Mock(return_value=4)

        with (
            patch.object(data_setup, "load_audio_data", return_value=audio_dataset) as load_audio,
            patch.object(data_setup, "load_vgg_data") as load_vgg,
            patch.object(data_setup, "construct_loader",
                         side_effect=[("val_sampler", "val_loader"),
                                      ("eval_sampler", "eval_loader")]),
        ):
            dataset, val_loader, eval_loader = data_setup.setup_val_datasets(cfg)

        self.assertIs(dataset, audio_dataset)
        self.assertEqual(val_loader, "val_loader")
        self.assertEqual(eval_loader, "eval_loader")
        load_audio.assert_called_once_with(cfg, cfg.data.PetAudio)
        load_vgg.assert_not_called()


if __name__ == "__main__":
    unittest.main()
