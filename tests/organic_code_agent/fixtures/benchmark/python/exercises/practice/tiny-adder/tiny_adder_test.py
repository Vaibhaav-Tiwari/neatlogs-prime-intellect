import unittest

from tiny_adder import add, total


class TinyAdderTest(unittest.TestCase):
    def test_add_positive(self):
        self.assertEqual(add(2, 3), 5)

    def test_add_negative(self):
        self.assertEqual(add(-2, -3), -5)

    def test_total_empty(self):
        self.assertEqual(total([]), 0)

    def test_total_values(self):
        self.assertEqual(total([1, 2, 3, 4]), 10)
