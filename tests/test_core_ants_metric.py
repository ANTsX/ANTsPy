"""
Test ants_image.py

nptest.assert_allclose
self.assertEqual
self.assertTrue

    def test_initialize_and_get_value(self):
        for img, metric in self.metrics:
            img2 = img.clone() * 1.1
            metric.set_fixed_image(img)
            metric.set_moving_image(img2)
            metric.set_sampling()
            metric.initialize()
            value = metric.get_value()

    def test__call__(self):
        for img, metric in self.metrics:
            img2 = img.clone() * 1.1
            imgmask = img > img.mean()
            imgmask2 = img2 > img2.mean()
            val = metric(img,img2)
            val = metric(img,img2, fixed_mask=imgmask, moving_mask=imgmask2)
            val = metric(img,img2, sampling_percentage=0.8)


"""

import os
import unittest
from unittest.mock import Mock
from common import run_tests

from tempfile import mktemp

import numpy as np
import numpy.testing as nptest

import ants
from ants.core.ants_metric import ANTsImageToImageMetric


class TestClass_ANTsImageToImageMetric(unittest.TestCase):
    """
    Test ants.ANTsImage class
    """
    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data('r16'))
        img3d = ants.image_read(ants.get_ants_data('mni'))
        metric2d = ants.new_ants_metric(precision='float', dimension=2)
        metric3d = ants.new_ants_metric(precision='float', dimension=3)

        self.imgs = [img2d, img3d]
        self.metrics = [metric2d, metric3d]

    def tearDown(self):
        pass

    def test__repr__(self):
        for metric in self.metrics:
            r = metric.__repr__()

    def test_precision(self):
        for metric in self.metrics:
            precison = metric.precision

    def dimension(self):
        for metric in self.metrics:
            dimension = metric.dimension

    def metrictype(self):
        for metric in self.metrics:
            mtype  = metric.metrictype

    def is_vector(self):
        for metric in self.metrics:
            isvec = metric.is_vector

    def pointer(self):
        for metric in self.metrics:
            ptr = metric.pointer

    def test_set_fixed_image(self):
        # def set_fixed_image(self, image):
        for img, metric in zip(self.imgs,self.metrics):
            metric.set_fixed_image(img)

    def test_set_fixed_mask(self):
        # def set_fixed_image(self, image):
        for img, metric in zip(self.imgs,self.metrics):
            mask = img > img.mean()
            metric.set_fixed_mask(img)

    def test_set_moving_image(self):
        # def set_fixed_image(self, image):
        for img, metric in zip(self.imgs,self.metrics):
            metric.set_moving_image(img)

    def test_set_moving_mask(self):
        # def set_fixed_image(self, image):
        for img, metric in zip(self.imgs,self.metrics):
            mask = img > img.mean()
            metric.set_moving_mask(img)

    def test_set_sampling(self):
        for img, metric in zip(self.imgs,self.metrics):

            with self.assertRaises(Exception):
                # set sampling without moving+fixed images
                metric.set_sampling()
            
            img2 = img.clone()
            metric.set_fixed_image(img)
            metric.set_moving_image(img2)
            metric.set_sampling()

    def test_initialize(self):
        for img, metric in zip(self.imgs,self.metrics):

            with self.assertRaises(Exception):
                # initialize without moving+fixed images
                metric.initialize()
            
            img2 = img.clone()
            metric.set_fixed_image(img)
            metric.set_moving_image(img2)
            metric.set_sampling()
            metric.initialize()

    def test_get_value(self):
        for img, metric in zip(self.imgs,self.metrics):

            with self.assertRaises(Exception):
                # initialize without moving+fixed images
                metric.get_value()
            
            img2 = img.clone()
            metric.set_fixed_image(img)
            metric.set_moving_image(img2)
            metric.set_sampling()
            metric.get_value()

    def test_call_resets_optional_masks(self):
        for dimension in (2, 3):
            data = np.ones((8,) * dimension, dtype=np.float32)
            fixed = ants.from_numpy(data)
            moving_data = data.copy()
            moving_data[4:] = 3
            moving = ants.from_numpy(moving_data)
            left = fixed.new_image_like((np.indices(data.shape)[0] < 4).astype('float32'))
            right = fixed.new_image_like(1 - left.numpy())
            metric = ants.new_ants_metric(dimension=dimension)
            cases = [({'fixed_mask': left, 'moving_mask': left}, 0),
                     ({}, 2),
                     ({'fixed_mask': left}, 0),
                     ({'moving_mask': right}, 4),
                     ({'fixed_mask': None, 'moving_mask': None}, 2)]
            for kwargs, expected in cases:
                with self.subTest(dimension=dimension, masks=tuple(kwargs)):
                    value = metric(fixed, moving, sampling_strategy='none', **kwargs)
                    self.assertAlmostEqual(value, expected)
                    self.assertIs(metric.fixed_mask, kwargs.get('fixed_mask'))
                    self.assertIs(metric.moving_mask, kwargs.get('moving_mask'))

    def test_disabling_sampling_restores_dense_evaluation(self):
        for dimension in (2, 3):
            fixed = ants.from_numpy(np.ones((10,) * dimension, dtype=np.float32))
            data = np.full(fixed.shape, 4, dtype=np.float32)
            data[:5] = 2
            moving = fixed.new_image_like(data)
            expected = ants.create_ants_metric(
                fixed, moving, sampling_strategy='none').get_value()
            self.assertAlmostEqual(expected, 5)
            for strategy in ('regular', 'random'):
                with self.subTest(dimension=dimension, strategy=strategy):
                    metric = ants.create_ants_metric(
                        fixed, moving, sampling_strategy=strategy,
                        sampling_percentage=0.2)
                    for _ in range(2):
                        metric.get_value()
                        metric.set_sampling('none', 1)
                        # get_value must reinitialize after changing sampling.
                        self.assertAlmostEqual(metric.get_value(), expected, places=6)
                        metric.set_sampling(strategy, 0.2)
                        metric.initialize()

    def test_sampling_change_invalidates_initialization(self):
        native = Mock(dimension=2)
        metric = ANTsImageToImageMetric(native)
        image = ants.from_numpy(np.ones((3, 4), dtype=np.float32))
        metric.set_fixed_image(image)
        metric.set_moving_image(image)
        metric.initialize()
        for strategy in ('regular', 'none', 'random', 'none'):
            with self.subTest(strategy=strategy):
                before = native.initialize.call_count
                metric.set_sampling(strategy, 0.5)
                native.setSampling.assert_called_with(strategy, 0.5)
                self.assertFalse(metric._is_initialized)
                metric.get_value()
                self.assertEqual(native.initialize.call_count, before + 1)

    def test_image_and_mask_changes_reinitialize_on_get_value(self):
        for dimension in (2, 3):
            image = ants.from_numpy(np.ones((3,) * dimension, dtype=np.float32))
            for setter in ('set_fixed_image', 'set_moving_image',
                           'set_fixed_mask', 'set_moving_mask'):
                with self.subTest(dimension=dimension, setter=setter):
                    native = Mock(dimension=dimension)
                    metric = ANTsImageToImageMetric(native)
                    metric.set_fixed_image(image)
                    metric.set_moving_image(image)
                    metric.get_value()
                    self.assertTrue(metric._is_initialized)
                    self.assertEqual(native.initialize.call_count, 1)
                    getattr(metric, setter)(image.clone())
                    self.assertFalse(metric._is_initialized)
                    metric.get_value()
                    self.assertTrue(metric._is_initialized)
                    self.assertEqual(native.initialize.call_count, 2)
                    metric.get_value()
                    self.assertEqual(native.initialize.call_count, 2)

    def test_clear_mask_setters(self):
        for dimension in (2, 3):
            fixed = ants.from_numpy(np.zeros((8,) * dimension, dtype=np.float32))
            data = np.ones(fixed.shape, dtype=np.float32)
            data[4:] = 3
            moving = fixed.new_image_like(data)
            mask = fixed.new_image_like((np.indices(fixed.shape)[0] < 4).astype('float32'))
            for name in ('fixed', 'moving'):
                with self.subTest(dimension=dimension, mask=name):
                    metric = ants.new_ants_metric(dimension=dimension)
                    self.assertAlmostEqual(metric(fixed, moving, sampling_strategy='none',
                                                   **{name + '_mask': mask}), 1)
                    getattr(metric, 'set_' + name + '_mask')(None)
                    self.assertIsNone(getattr(metric, name + '_mask'))
                    self.assertFalse(metric._is_initialized)
                    self.assertAlmostEqual(metric.get_value(), 5)

    def test_mask_clear_native_boundary(self):
        native = Mock(dimension=2)
        metric = ANTsImageToImageMetric(native)
        image = ants.from_numpy(np.ones((3, 4), dtype=np.float32))
        metric(image, image, fixed_mask=image, moving_mask=image,
               sampling_strategy='none')
        native.setFixedImage.assert_called_with(image.pointer, True)
        native.setMovingImage.assert_called_with(image.pointer, True)
        native.clearFixedMask.assert_not_called()
        native.clearMovingMask.assert_not_called()
        metric(image, image, sampling_strategy='none')
        native.clearFixedMask.assert_called_once_with()
        native.clearMovingMask.assert_called_once_with()
        self.assertIsNone(metric.fixed_mask)
        self.assertIsNone(metric.moving_mask)
        for name in ('fixed', 'moving'):
            metric._is_initialized = True
            getattr(metric, 'set_' + name + '_mask')(None)
            self.assertFalse(metric._is_initialized)

    def test__call__(self):
        for img, metric in zip(self.imgs,self.metrics):
            img2 = img.clone() * 1.1
            imgmask = img > img.mean()
            imgmask2 = img2 > img2.mean()
            val = metric(img,img2)
            # val = metric(img,img2, fixed_mask=imgmask, moving_mask=imgmask2)
            val = metric(img,img2, sampling_percentage=0.8)


if __name__ == '__main__':
    run_tests()
