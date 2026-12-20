import unittest
from detect import select, demo


class TestDetection(unittest.TestCase):
    def test_filter(self):
        img, rows = demo()
        kept = select(rows, *img.size, .4)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]['center_px'], [432, 166])
        self.assertEqual(select(rows, *img.size, .95), [])

    def test_clip(self):
        rows = [('a', .5, [-2, 4, 20, 7]), ('b', .9, [4, 2, 4, 6])]
        self.assertEqual(select(rows, 10, 10, .5)[0]['xyxy'], [0, 4, 9, 7])
        self.assertEqual(len(select(rows, 10, 10, .5)), 1)
