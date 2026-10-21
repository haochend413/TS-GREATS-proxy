import sys
import unittest
from unittest import mock

import run


class GreatsDiversityFlagTests(unittest.TestCase):
    def test_parser_accepts_underscore_and_hyphen_spellings(self):
        for spelling in ('--greats_diversity', '--greats-diversity'):
            with self.subTest(spelling=spelling), mock.patch.object(
                    sys, 'argv', ['run.py', 'train', spelling]):
                self.assertTrue(run.build_args().greats_diversity)

    def test_switch_enables_identity_hessian_weight(self):
        doc = {
            'selection': {
                'options': {
                    'greats': {'guiding_size': 32, 'diversity_weight': 0.25},
                    'mmd_batch': {'start_step': 100},
                }
            }
        }
        out = run.enable_greats_diversity(doc)
        self.assertIs(out, doc)
        self.assertEqual(
            doc['selection']['options']['greats']['diversity_weight'], 1.0)
        self.assertEqual(
            doc['selection']['options']['greats']['guiding_size'], 32)
        self.assertEqual(
            doc['selection']['options']['mmd_batch']['start_step'], 100)


if __name__ == '__main__':
    unittest.main()
