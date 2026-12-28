"""
Test ants.learn module

nptest.assert_allclose
self.assertEqual
self.assertTrue
"""

import os
import unittest
from common import run_tests
from tempfile import mktemp

import numpy as np
import numpy.testing as nptest

import ants

class TestModule_decomposition(unittest.TestCase):

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_sparse_decom2_example(self):
        mat = np.random.randn(20, 100)
        mat2 = np.random.randn(20, 90)
        mydecom = ants.sparse_decom2(inmatrix = (mat,mat2), 
                                    sparseness=(0.1,0.3), nvecs=3, 
                                    its=3, perms=10)

    def test_initialize_eigenanatomy_example(self):
        mat = np.random.randn(4,100).astype('float32')
        init = ants.initialize_eigenanatomy(mat)

        img = ants.image_read(ants.get_ants_data('r16'))
        segs = ants.kmeans_segmentation(img, 3)
        init = ants.initialize_eigenanatomy(segs['segmentation'])


    def test_eig_seg_example(self):
        mylist = [ants.image_read(ants.get_ants_data('r16')),
                  ants.image_read(ants.get_ants_data('r27')),
                  ants.image_read(ants.get_ants_data('r85'))]
        myseg = ants.eig_seg(ants.get_mask(mylist[0]), mylist)

        mylist = [ants.image_read(ants.get_ants_data('r16')),
                  ants.image_read(ants.get_ants_data('r27')),
                  ants.image_read(ants.get_ants_data('r85'))]
        myseg = ants.eig_seg(ants.get_mask(mylist[0]), mylist, cthresh=2)

        mylist = [ants.image_read(ants.get_ants_data('r16')),
                  ants.image_read(ants.get_ants_data('r27')),
                  ants.image_read(ants.get_ants_data('r85'))]
        myseg = ants.eig_seg(ants.get_mask(mylist[0]), mylist, apply_segmentation_to_images=True)

    def test_eig_seg_apply_segmentation_to_images(self):
        mask = ants.from_numpy(np.ones((8, 8), dtype='float32'))
        first = np.ones((8, 8), dtype='float32')
        first[:, :4] = 2
        second = 3 - first
        mylist = [ants.from_numpy(first), ants.from_numpy(second)]
        myseg = ants.eig_seg(mask, mylist, apply_segmentation_to_images=True, smooth=0)
        nptest.assert_array_equal(myseg.numpy(), np.where(first > second, 1, 2))
        nptest.assert_array_equal(mylist[0].numpy(), np.where(first > second, first, 0))
        nptest.assert_array_equal(mylist[1].numpy(), np.where(second > first, second, 0))

    def test_eig_seg_cthresh_last_label(self):
        mask = ants.from_numpy(np.ones((8, 8), dtype='float32'))
        first = np.ones((8, 8), dtype='float32')
        second = np.zeros((8, 8), dtype='float32')
        second[:, 5:] = 2
        second[0, 0] = 2
        mylist = [ants.from_numpy(first), ants.from_numpy(second)]
        myseg = ants.eig_seg(mask, mylist, cthresh=2, smooth=0)
        expected = np.where(second > first, 2, 1)
        expected[0, 0] = 0
        nptest.assert_array_equal(myseg.numpy(), expected)


if __name__ == '__main__':
    run_tests()