import unittest

from mmdproxy.data.series import resolve_channel


class ChannelResolutionTests(unittest.TestCase):
    def test_numeric_column_name_takes_precedence_over_position(self):
        self.assertEqual(resolve_channel('6', ['6']), '6')
        self.assertEqual(resolve_channel('1', ['7', '1', '9']), '1')

    def test_numeric_string_falls_back_to_position(self):
        self.assertEqual(resolve_channel('1', ['HUFL', 'HULL', 'MUFL']), 'HULL')

    def test_integer_is_always_a_position(self):
        self.assertEqual(resolve_channel(1, ['7', '1', '9']), '1')

    def test_named_column_is_unchanged(self):
        self.assertEqual(resolve_channel('OT', ['HUFL', 'OT']), 'OT')


if __name__ == '__main__':
    unittest.main()
