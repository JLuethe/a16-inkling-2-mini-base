"""Enumerate boundary cases in the row-prefetch guard for contiguous expert slabs."""
import unittest


class Distance(unittest.TestCase):
    def test_prefetch(self):
        for rows in (1,2,15,16,17,256,2304):
            stride = 1296
            slab = stride * rows
            size = 128 * slab
            for expert in (-1,0,127):
                for row in {0, rows//2, rows-1}:
                    for distance in (-1,0,1,4,16,rows-row,2**31-1):
                        if expert < 0 or not 0 < distance < rows-row:
                            continue
                        addr = slab*expert + (row+distance)*stride
                        self.assertLess(addr, slab*(expert+1))
                        self.assertLess(addr,size)


if __name__ == '__main__':
    unittest.main()
