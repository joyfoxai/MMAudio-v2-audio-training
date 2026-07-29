import unittest
from mmaudio.model.sequence_config import CONFIG_16K, CONFIG_44K
from mmaudio.model.sequence_config import get_sequence_config_for_model


class TrainSequenceConfigTest(unittest.TestCase):

    def test_large_44k_v2_uses_44k_sequence_config(self):
        self.assertIs(get_sequence_config_for_model('large_44k_v2'), CONFIG_44K)

    def test_small_16k_uses_16k_sequence_config(self):
        self.assertIs(get_sequence_config_for_model('small_16k'), CONFIG_16K)

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            get_sequence_config_for_model('unknown')


if __name__ == '__main__':
    unittest.main()
