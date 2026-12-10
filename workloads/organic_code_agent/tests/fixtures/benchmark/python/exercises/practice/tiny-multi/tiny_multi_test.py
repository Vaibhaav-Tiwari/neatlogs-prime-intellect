import unittest

from test_helpers import EXPECTED_DOUBLE
from tiny_multi import scale


class TinyMultiTest(unittest.TestCase):
    def test_double(self):
        self.assertEqual(scale([1, 2, 3], 2), EXPECTED_DOUBLE)

    def test_returns_list(self):
        self.assertIsInstance(scale([1], 3), list)
