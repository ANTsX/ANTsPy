"""
Test utils module
"""

import os
import sys
import unittest
import warnings
from tempfile import TemporaryDirectory
from unittest.mock import patch

from requests import HTTPError, Response

from common import run_tests, assert_same_image
from copy import deepcopy

import math
import numpy.testing as nptest
import numpy as np
import pandas as pd
try:
    import SimpleITK as sitk
except ImportError:
    sitk = None

try:
    import nibabel as nib
except ImportError:
    nib = None

import ants


class TestGetAntsData(unittest.TestCase):

    def test_http_error_does_not_create_cached_file(self):
        response = Response()
        response.status_code = 404
        response._content = b"Not Found"
        with TemporaryDirectory() as cache_dir:
            target = os.path.join(cache_dir, "r16.jpg")
            with patch("requests.get", return_value=response):
                with self.assertRaises(HTTPError):
                    ants.get_ants_data("r16", target_file_name=target,
                                       antsx_cache_directory=cache_dir)
            self.assertFalse(os.path.exists(target))

    def test_successful_download_writes_response_content(self):
        response = Response()
        response.status_code = 200
        response._content = b"image data"
        with TemporaryDirectory() as cache_dir:
            target = os.path.join(cache_dir, "r16.jpg")
            with patch("requests.get", return_value=response):
                result = ants.get_ants_data("r16", target_file_name=target,
                                            antsx_cache_directory=cache_dir)
            self.assertEqual(result, target)
            with open(target, "rb") as downloaded:
                self.assertEqual(downloaded.read(), response.content)


    def test_default_file_names_use_cache_directory(self):
        for file_id, filename in (('r16', 'r16slice.jpg'), ('mni', 'mni.nii.gz'),
                                  ('pcasl', 'pcasl.nii.gz')):
            for trailing_separator in (False, True):
                with self.subTest(file_id=file_id, trailing_separator=trailing_separator):
                    with TemporaryDirectory() as directory:
                        cache_dir = os.path.join(directory, 'cache')
                        requested_cache = cache_dir + os.sep if trailing_separator else cache_dir
                        response = Response()
                        response.status_code = 200
                        response._content = b'image data'
                        with patch('requests.get', return_value=response) as get:
                            result = ants.get_ants_data(
                                file_id, antsx_cache_directory=requested_cache)
                        self.assertEqual(result, os.path.join(cache_dir, filename))
                        get.assert_called_once()
                        with open(result, 'rb') as downloaded:
                            self.assertEqual(downloaded.read(), response.content)
                        self.assertFalse(os.path.exists(os.path.join(directory, 'cache' + filename)))

    def test_existing_default_file_skips_download(self):
        for file_id, filename in (('r16', 'r16slice.jpg'), ('mni', 'mni.nii.gz'),
                                  ('pcasl', 'pcasl.nii.gz')):
            for trailing_separator in (False, True):
                with self.subTest(file_id=file_id, trailing_separator=trailing_separator):
                    with TemporaryDirectory() as directory:
                        cache_dir = os.path.join(directory, 'cache')
                        os.mkdir(cache_dir)
                        target = os.path.join(cache_dir, filename)
                        with open(target, 'wb') as cached:
                            cached.write(b'cached image data')
                        requested_cache = cache_dir + os.sep if trailing_separator else cache_dir
                        with patch('requests.get', side_effect=AssertionError('Unexpected download')) as get:
                            result = ants.get_ants_data(
                                file_id, antsx_cache_directory=requested_cache)
                        get.assert_not_called()
                        self.assertEqual(result, target)
                        with open(result, 'rb') as cached:
                            self.assertEqual(cached.read(), b'cached image data')

    def test_explicit_target_overrides_cache_directory(self):
        for file_id in ('r16', 'mni', 'pcasl'):
            with self.subTest(file_id=file_id):
                with TemporaryDirectory() as directory:
                    cache_dir = os.path.join(directory, 'cache')
                    target = os.path.join(directory, 'explicit-image.bin')
                    response = Response()
                    response.status_code = 200
                    response._content = b'explicit image data'
                    with patch('requests.get', return_value=response) as get:
                        first = ants.get_ants_data(
                            file_id, target_file_name=target, antsx_cache_directory=cache_dir)
                        second = ants.get_ants_data(
                            file_id, target_file_name=target, antsx_cache_directory=cache_dir)
                    get.assert_called_once()
                    self.assertEqual(first, target)
                    self.assertEqual(second, target)
                    with open(target, 'rb') as downloaded:
                        self.assertEqual(downloaded.read(), response.content)
                    self.assertEqual(os.listdir(cache_dir), [])


class TestModule_iMath(unittest.TestCase):

    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data('r16'))
        #img3d = ants.image_read(ants.get_ants_data('mni')).resample_image((2,2,2))
        self.imgs = [img2d]

    def tearDown(self):
        pass

    def test_iMath_example(self):
        img = ants.image_read(ants.get_ants_data('r16'))
        img2 = ants.iMath(img, 'Canny', 1, 5, 12)

    def test_iMath_options(self):
        for img in self.imgs:
            # Grayscale dilation
            img_gd = ants.iMath(img, 'GD', 3)
            self.assertTrue(ants.image_physical_space_consistency(img_gd, img))
            self.assertTrue(not ants.allclose(img_gd, img))

            # Grayscale erosion
            img_tx = ants.iMath(img, 'GE', 3)
            self.assertTrue(ants.image_physical_space_consistency(img_tx, img))
            self.assertFalse(ants.allclose(img_tx, img))

            # Morphological dilation
            img_tx = ants.iMath(img, 'MD', 3)
            self.assertTrue(ants.image_physical_space_consistency(img_tx, img))
            self.assertFalse(ants.allclose(img_tx, img))

            # Morphological erosion
            img_tx = ants.iMath(img, 'ME', 3)
            self.assertTrue(ants.image_physical_space_consistency(img_tx, img))
            self.assertFalse(ants.allclose(img_tx, img))

            # Morphological closing
            img_tx = ants.iMath(img, 'MC', 3)
            self.assertTrue(ants.image_physical_space_consistency(img_tx, img))
            self.assertTrue(not ants.allclose(img_tx, img))

            # Morphological opening
            img_tx = ants.iMath(img, 'MO', 3)
            self.assertTrue(ants.image_physical_space_consistency(img_tx, img))
            self.assertTrue(not ants.allclose(img_tx, img))

            # Pad image - ERRORS
            #img_tx = ants.iMath(img, 'PadImage', 2)

            # PeronaMalik - ERRORS
            #img_tx = ants.iMath(img, 'PeronaMalik', 10, 0.5)

            # Maurer Distance
            img_tx = ants.iMath(img, 'MaurerDistance')
            self.assertTrue(ants.image_physical_space_consistency(img_tx, img))
            self.assertTrue(not ants.allclose(img_tx, img))

            # Danielsson Distance Map
            #img_tx = ants.iMath(img, 'DistanceMap')
            #self.assertTrue(ants.image_physical_space_consistency(img_tx, img))
            #self.assertTrue(not ants.allclose(img_tx, img))

            # Image gradient
            img_tx = ants.iMath(img, 'Grad', 1)
            self.assertTrue(ants.image_physical_space_consistency(img_tx, img))
            self.assertTrue(not ants.allclose(img_tx, img))

            # Laplacian
            img_tx = ants.iMath(img, 'Laplacian', 1, 1)
            self.assertTrue(ants.image_physical_space_consistency(img_tx, img))
            self.assertTrue(not ants.allclose(img_tx, img))

class TestModule_bias_correction(unittest.TestCase):
    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data("r16"))
        img3d = ants.image_read(ants.get_ants_data("mni")).resample_image((2, 2, 2))
        self.imgs = [img2d, img3d]

    def tearDown(self):
        pass

    def test_n3_bias_field_correction_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        image_n3 = ants.n3_bias_field_correction(image)

    def test_n3_bias_field_correction(self):
        for img in self.imgs:
            image_n3 = ants.n3_bias_field_correction(img)

    def test_n4_bias_field_correction_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        image_n4 = ants.n4_bias_field_correction(image)

        # spline param list
        image_n4 = ants.n4_bias_field_correction(image, spline_param=(10, 10))

        # image not float
        image_ui = image.clone("unsigned int")
        image_n4 = ants.n4_bias_field_correction(image_ui)

        # weight mask
        mask = ants.image_clone(image > image.mean(), pixeltype="float")
        ants.n4_bias_field_correction(image, weight_mask=mask)

        # len(spline_param) != img.dimension
        with self.assertRaises(Exception):
            ants.n4_bias_field_correction(image, spline_param=(10, 10, 10))

        # weight mask not ANTsImage
        with self.assertRaises(Exception):
            ants.n4_bias_field_correction(image, weight_mask=0.4)

    def test_n4_bias_field_correction(self):
        # def n4_bias_field_correction(image, mask=None, shrink_factor=4,
        #                     convergence={'iters':[50,50,50,50], 'tol':1e-07},
        #                     spline_param=200, verbose=False, weight_mask=None):
        for img in self.imgs:
            image_n4 = ants.n4_bias_field_correction(img)
            mask = ants.image_clone(img > img.mean(), pixeltype="float")
            image_n4 = ants.n4_bias_field_correction(img, mask=mask)

    def test_abp_n4_example(self):
        img = ants.image_read(ants.get_ants_data("r16"))
        img = ants.iMath(img, "Normalize") * 255.0
        img2 = ants.abp_n4(img)

    def test_abp_n4(self):
        # def abp_n4(image, intensity_truncation=(0.025,0.975,256), mask=None, usen3=False):
        for img in self.imgs:
            img2 = ants.abp_n4(img)
            img3 = ants.abp_n4(img, usen3=True)

        # intensity trunction doesnt have three values
        with self.assertRaises(Exception):
            img = self.imgs[0]
            ants.abp_n4(img, intensity_truncation=(1, 2))


class TestModule_channels(unittest.TestCase):
    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data("r16"))
        img3d = ants.image_read(ants.get_ants_data("mni"))
        self.imgs = [img2d, img3d]
        arr2d = np.random.randn(69, 70, 4).astype("float32")
        arr3d = np.random.randn(69, 70, 71, 4).astype("float32")
        self.comparrs = [arr2d, arr3d]

    def tearDown(self):
        pass

    def test_merge_channels(self):
        for img in self.imgs:
            imglist = [img.clone(), img.clone()]
            merged_img = ants.merge_channels(imglist)

            self.assertEqual(merged_img.shape, img.shape)
            self.assertEqual(merged_img.components, len(imglist))
            nptest.assert_allclose(merged_img.numpy()[..., 0], imglist[0].numpy())

            imglist = [img.clone(), img.clone(), img.clone(), img.clone()]
            merged_img = ants.merge_channels(imglist)

            self.assertEqual(merged_img.shape, img.shape)
            self.assertEqual(merged_img.components, len(imglist))
            nptest.assert_allclose(merged_img.numpy()[..., 0], imglist[-1].numpy())

        for comparr in self.comparrs:
            imglist = [
                ants.from_numpy(comparr[..., i].copy())
                for i in range(comparr.shape[-1])
            ]
            merged_img = ants.merge_channels(imglist)
            for i in range(comparr.shape[-1]):
                nptest.assert_allclose(merged_img.numpy()[..., i], comparr[..., i])


class TestModule_crop_image(unittest.TestCase):
    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data("r16"))
        img3d = ants.image_read(ants.get_ants_data("mni")).resample_image((2, 2, 2))
        self.imgs = [img2d, img3d]

    def tearDown(self):
        pass

    def test_crop_image_example(self):
        fi = ants.image_read(ants.get_ants_data("r16"))
        cropped = ants.crop_image(fi)
        cropped = ants.crop_image(fi, fi, 100)

        # image not float type
        cropped = ants.crop_image(fi.clone("unsigned int"))

        # label image not float
        cropped = ants.crop_image(fi, fi.clone("unsigned int"), 100)

        # channel image
        fi = ants.image_read( ants.get_ants_data('r16') )
        cropped = ants.crop_image(fi)
        fi2 = ants.merge_channels([fi,fi])
        cropped2 = ants.crop_image(fi2)

        self.assertEqual(cropped.shape, cropped2.shape)

    def test_crop_indices_example(self):
        fi = ants.image_read(ants.get_ants_data("r16"))
        cropped = ants.crop_indices(fi, (10, 10), (100, 100))
        cropped = ants.smooth_image(cropped, 5)
        decropped = ants.decrop_image(cropped, fi)

        # image not float
        cropped = ants.crop_indices(fi.clone("unsigned int"), (10, 10), (100, 100))

        # image dim not equal to indices
        with self.assertRaises(Exception):
            cropped = ants.crop_indices(fi, (10, 10, 10), (100, 100))
            cropped = ants.crop_indices(fi, (10, 10), (100, 100, 100))

        # vector images
        fi = ants.image_read( ants.get_ants_data("r16"))
        cropped = ants.crop_indices( fi, (10,10), (100,100) )
        fi2 = ants.merge_channels([fi,fi])
        cropped2 = ants.crop_indices( fi, (10,10), (100,100) )
        self.assertEqual(cropped.shape, cropped2.shape)

    def test_decrop_image_example(self):
        fi = ants.image_read(ants.get_ants_data("r16"))
        mask = ants.get_mask(fi)
        cropped = ants.crop_image(fi, mask, 1)
        cropped = ants.smooth_image(cropped, 1)
        decropped = ants.decrop_image(cropped, fi)

        # image not float
        cropped = ants.crop_image(fi.clone("unsigned int"), mask, 1)

        # full image not float
        cropped = ants.crop_image(fi, mask.clone("unsigned int"), 1)

    def test_decrop_image_multichannel(self):
        for shape in ((5, 7), (5, 7, 9)):
            ndim = len(shape)
            for dtype in (np.uint8, np.uint32, np.float32, np.float64):
                with self.subTest(shape=shape, dtype=dtype):
                    fi = ants.from_numpy(
                        np.arange(np.prod(shape)).reshape(shape).astype(dtype),
                        origin=tuple(range(10, 10 + ndim)),
                        spacing=tuple(range(2, 2 + ndim)),
                        direction=np.diag([-1] + [1] * (ndim - 1)),
                        pixeltype=np.dtype(dtype).name)
                    second = fi.clone()
                    second.view()[:] += 10
                    fi2 = ants.merge_channels([fi, second])
                    self.assertEqual(fi2.dtype, np.dtype(dtype).name)
                    cropped = ants.crop_indices(fi2, (1,) * ndim, tuple(s - 1 for s in shape))
                    cropped[:] = 7
                    for full in (fi2, fi):
                        decropped = ants.decrop_image(cropped, full)
                        self.assertEqual(decropped.numpy().shape, shape + (2,))
                        expected = full.numpy().copy() if full.has_components else np.stack([full.numpy()] * 2, axis=-1)
                        expected[(slice(1, -1),) * ndim + (slice(None),)] = 7
                        assert_same_image(decropped, ants.from_numpy(
                            expected, origin=fi.origin, spacing=fi.spacing,
                            direction=fi.direction, has_components=True,
                            pixeltype='float' if fi.pixeltype == 'double' else fi.pixeltype))

        with self.assertRaises(ValueError):
            ants.decrop_image(cropped, ants.merge_channels([fi, fi, fi]))

    def test_decrop_image_double_returns_float32(self):
        for shape in ((5, 7), (5, 7, 9)):
            ndim = len(shape)
            data = np.full(shape, 1 + 2**-30, dtype=np.float64)
            full = ants.from_numpy(data, pixeltype='double')
            crop_data = np.full((2,) * ndim, 2 + 2**-29, dtype=np.float64)
            crop = ants.from_numpy(crop_data, origin=(1,) * ndim, pixeltype='double')
            for components in (1, 2):
                with self.subTest(shape=shape, components=components):
                    source = crop if components == 1 else ants.merge_channels([crop] * components)
                    destination = full if components == 1 else ants.merge_channels([full] * components)
                    result = ants.decrop_image(source, destination)
                    expected = data.astype(np.float32)
                    expected[(slice(1, 3),) * ndim] = crop_data.astype(np.float32)
                    if components > 1:
                        expected = np.stack([expected] * components, axis=-1)
                    self.assertEqual(result.pixeltype, 'float')
                    nptest.assert_array_equal(result.numpy(), expected)
                    self.assertEqual(source.pixeltype, 'double')
                    self.assertEqual(destination.pixeltype, 'double')

    def test_decrop_image_rejects_scalar_crop_with_multichannel_destination(self):
        fi = ants.from_numpy(np.ones((5, 7), dtype=np.float32))
        cropped = ants.crop_indices(fi, (1, 1), (4, 6))
        for count in (1, 2):
            with self.subTest(components=count), self.assertRaisesRegex(ValueError, 'scalar full_image'):
                ants.decrop_image(cropped, ants.merge_channels([fi] * count))

    def test_decrop_image_rgb(self):
        for shape in ((5, 7), (5, 7, 9)):
            ndim = len(shape)
            direction = np.eye(ndim)
            direction[:2, :2] = [[0, -1], [1, 0]]
            rgb = ants.from_numpy(
                np.arange(np.prod(shape) * 3).reshape(shape + (3,)).astype(np.uint8),
                origin=tuple(range(10, 10 + ndim)), spacing=tuple(range(2, 2 + ndim)),
                direction=direction, is_rgb=True)
            vector = rgb.rgb_to_vector()
            cropped = ants.crop_indices(vector, (1,) * ndim, tuple(s - 1 for s in shape))
            cropped.view()[:] = 7
            scalar = ants.split_channels(vector)[0]
            for crop in (cropped, cropped.vector_to_rgb()):
                for full in (rgb, vector, scalar):
                    with self.subTest(shape=shape, crop_rgb=crop.is_rgb, full_rgb=full.is_rgb,
                                      full_components=full.components):
                        result = ants.decrop_image(crop, full)
                        expected = full.numpy() if full.has_components else np.stack([full.numpy()] * 3, axis=-1)
                        expected[(slice(1, -1),) * ndim + (slice(None),)] = 7
                        self.assertEqual(result.is_rgb, crop.is_rgb)
                        assert_same_image(result, ants.from_numpy(
                            expected, origin=rgb.origin, spacing=rgb.spacing,
                            direction=rgb.direction, has_components=True, is_rgb=crop.is_rgb))

class TestModule_pad_image(unittest.TestCase):
    def setUp(self):
        self.img2d = ants.image_read(ants.get_ants_data("r16"))
        self.img3d = ants.image_read(ants.get_ants_data("mni")).resample_image((2, 2, 2))

    def tearDown(self):
        pass

    def test_pad_image_example(self):
        img = self.img2d.clone()
        img.set_origin((0, 0))
        img.set_spacing((2, 2))
        # isotropic pad via pad_width
        padded = ants.pad_image(img, pad_width=(10, 10))
        self.assertEqual(padded.shape, (img.shape[0] + 10, img.shape[1] + 10))
        for img_orig_elem, pad_orig_elem in zip(img.origin, padded.origin):
            self.assertAlmostEqual(pad_orig_elem, img_orig_elem - 10, places=3)

        img = self.img2d.clone()
        img.set_origin((0, 0))
        img.set_spacing((2, 2))
        img = ants.resample_image(img, (128,128), 1, 1)
        # isotropic pad via shape
        padded = ants.pad_image(img, shape=(160,160))
        self.assertSequenceEqual(padded.shape, (160, 160))

        img = self.img3d.clone()
        img = ants.resample_image(img, (128,160,96), 1, 1)
        padded = ants.pad_image(img)
        self.assertSequenceEqual(padded.shape, (160, 160, 160))

        # pad only on superior side
        img = self.img3d.clone()
        padded = ants.pad_image(img, pad_width=[(0,4),(0,8),(0,12)])
        self.assertSequenceEqual(padded.shape, (img.shape[0] + 4, img.shape[1] + 8, img.shape[2] + 12))
        self.assertSequenceEqual(img.origin, padded.origin)

    def test_pad_image_multichannel(self):
        for shape in ((5, 7), (5, 7, 9)):
            ndim = len(shape)
            for dtype in (np.uint8, np.uint32, np.float32, np.float64):
                img = ants.from_numpy(np.arange(np.prod(shape)).reshape(shape).astype(dtype),
                                      origin=tuple(range(10, 10 + ndim)),
                                      spacing=tuple(range(2, 2 + ndim)),
                                      direction=np.diag([-1] + [1] * (ndim - 1)),
                                      pixeltype=np.dtype(dtype).name)
                second = img.clone()
                second.view()[:] += 10
                img2 = ants.merge_channels([img, second])
                self.assertEqual(img2.dtype, np.dtype(dtype).name)
                for kwargs in ({'pad_width': [(1, 2)] * ndim, 'value': 7},
                               {'shape': tuple(s + 3 for s in shape)}, {}):
                    with self.subTest(shape=shape, dtype=dtype, kwargs=kwargs):
                        padded, lower, upper = ants.pad_image(img2, return_padvals=True, **kwargs)
                        self.assertEqual(padded.numpy().shape, padded.shape + (2,))
                        self.assertEqual(padded.pixeltype, 'float' if img2.pixeltype == 'double' else img2.pixeltype)
                        expected_data = np.pad(img2.numpy(), list(zip(lower, upper)) + [(0, 0)],
                                               constant_values=kwargs.get('value', 0))
                        nptest.assert_array_equal(padded.numpy(), expected_data)
                        for channel, original in zip(ants.split_channels(padded), ants.split_channels(img2)):
                            expected, lo, hi = ants.pad_image(original, return_padvals=True, **kwargs)
                            self.assertEqual((lower, upper), (lo, hi))
                            assert_same_image(channel, expected)

                        assert_same_image(ants.pad_image(img2, **kwargs), padded)

    def test_pad_image_double_returns_float32(self):
        for shape in ((5, 7), (5, 7, 9)):
            ndim = len(shape)
            data = np.full(shape, 1 + 2**-30, dtype=np.float64)
            image = ants.from_numpy(data, pixeltype='double')
            value = 2 + 2**-29
            for components in (1, 2):
                with self.subTest(shape=shape, components=components):
                    source = image if components == 1 else ants.merge_channels([image] * components)
                    padded = ants.pad_image(source, pad_width=[(1, 2)] * ndim, value=value)
                    expected = np.pad(data.astype(np.float32), [(1, 2)] * ndim,
                                      constant_values=np.float32(value))
                    if components > 1:
                        expected = np.stack([expected] * components, axis=-1)
                    self.assertEqual(padded.pixeltype, 'float')
                    nptest.assert_array_equal(padded.numpy(), expected)
                    self.assertEqual(source.pixeltype, 'double')

    def test_pad_image_rgb(self):
        for shape in ((5, 7), (5, 7, 9)):
            ndim = len(shape)
            direction = np.eye(ndim)
            direction[:2, :2] = [[0, -1], [1, 0]]
            rgb = ants.from_numpy(
                np.arange(np.prod(shape) * 3).reshape(shape + (3,)).astype(np.uint8),
                origin=tuple(range(10, 10 + ndim)), spacing=tuple(range(2, 2 + ndim)),
                direction=direction, is_rgb=True)
            widths = [(1, 2), (3, 4)] + [(2, 1)] * (ndim - 2)
            with self.subTest(shape=shape):
                padded, lower, upper = ants.pad_image(rgb, pad_width=widths, value=7, return_padvals=True)
                self.assertTrue(padded.is_rgb)
                self.assertEqual(lower, [p[0] for p in widths])
                self.assertEqual(upper, [p[1] for p in widths])
                nptest.assert_array_equal(padded.numpy(), np.pad(rgb.numpy(), widths + [(0, 0)],
                                                               constant_values=7))
                for actual, original in zip(ants.split_channels(padded.rgb_to_vector()),
                                            ants.split_channels(rgb.rgb_to_vector())):
                    assert_same_image(actual, ants.pad_image(original, pad_width=widths, value=7))
                assert_same_image(ants.pad_image(rgb, pad_width=widths, value=7), padded)

class TestModule_denoise_image(unittest.TestCase):
    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data("r16"))
        img3d = ants.image_read(ants.get_ants_data("mni")).resample_image((2, 2, 2))
        self.imgs = [img2d, img3d]

    def tearDown(self):
        pass

    def test_denoise_image_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        # add fairly large salt and pepper noise
        imagenoise = image + np.random.randn(*image.shape).astype("float32") * 5
        imagedenoise = ants.denoise_image(imagenoise, image > image.mean())


class TestModule_fit_bspline_object_to_scattered_data(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_fit_bspline_object_to_scattered_data_1d_curve_example(self):
        x = np.linspace(-4, 4, num=100) + np.random.uniform(-0.1, 0.1, 100)
        u = np.linspace(0, 1.0, num=len(x))
        scattered_data = np.expand_dims(u, axis=-1)
        parametric_data = np.expand_dims(u, axis=-1)
        spacing = 1/(len(x)-1) * 1.0
        bspline_curve = ants.fit_bspline_object_to_scattered_data(
            scattered_data, parametric_data,
            parametric_domain_origin=[0.0], parametric_domain_spacing=[spacing],
            parametric_domain_size=[len(x)], is_parametric_dimension_closed=None,
            number_of_fitting_levels=5, mesh_size=1)

    def test_fit_bspline_object_to_scattered_data_2d_curve_example(self):
        x = np.linspace(-4, 4, num=100)
        y = np.exp(-np.multiply(x, x)) + np.random.uniform(-0.1, 0.1, len(x))
        u = np.linspace(0, 1.0, num=len(x))
        scattered_data = np.column_stack((x, y))
        parametric_data = np.expand_dims(u, axis=-1)
        spacing = 1/(len(x)-1) * 1.0
        bspline_curve = ants.fit_bspline_object_to_scattered_data(
            scattered_data, parametric_data,
            parametric_domain_origin=[0.0], parametric_domain_spacing=[spacing],
            parametric_domain_size=[len(x)], is_parametric_dimension_closed=None,
            number_of_fitting_levels=5, mesh_size=1)

    def test_fit_bspline_object_to_scattered_data_3d_curve_example(self):
        x = np.linspace(-4, 4, num=100)
        y = np.exp(-np.multiply(x, x)) + np.random.uniform(-0.1, 0.1, len(x))
        z = np.exp(-np.multiply(x, y)) + np.random.uniform(-0.1, 0.1, len(x))
        u = np.linspace(0, 1.0, num=len(x))
        scattered_data = np.column_stack((x, y))
        parametric_data = np.expand_dims(u, axis=-1)
        spacing = 1/(len(x)-1) * 1.0
        bspline_curve = ants.fit_bspline_object_to_scattered_data(
            scattered_data, parametric_data,
            parametric_domain_origin=[0.0], parametric_domain_spacing=[spacing],
            parametric_domain_size=[len(x)], is_parametric_dimension_closed=None,
            number_of_fitting_levels=5, mesh_size=1)

    def test_fit_bspline_object_to_scattered_data_2d_scalar_field_example(self):
        number_of_random_points = 10000
        img = ants.image_read( ants.get_ants_data("r16"))
        img_array = img.numpy()
        row_indices = np.random.choice(range(2, img_array.shape[0]), number_of_random_points)
        col_indices = np.random.choice(range(2, img_array.shape[1]), number_of_random_points)
        scattered_data = np.zeros((number_of_random_points, 1))
        parametric_data = np.zeros((number_of_random_points, 2))
        for i in range(number_of_random_points):
            scattered_data[i,0] = img_array[row_indices[i], col_indices[i]]
            parametric_data[i,0] = row_indices[i]
            parametric_data[i,1] = col_indices[i]
        bspline_img = ants.fit_bspline_object_to_scattered_data(
            scattered_data, parametric_data,
            parametric_domain_origin=[0.0, 0.0],
            parametric_domain_spacing=[1.0, 1.0],
            parametric_domain_size = img.shape,
            number_of_fitting_levels=7, mesh_size=1)

    def test_fit_bspline_object_to_scattered_data_3d_scalar_field_example(self):
        number_of_random_points = 10000
        img = ants.image_read( ants.get_ants_data("mni"))
        img_array = img.numpy()
        row_indices = np.random.choice(range(2, img_array.shape[0]), number_of_random_points)
        col_indices = np.random.choice(range(2, img_array.shape[1]), number_of_random_points)
        dep_indices = np.random.choice(range(2, img_array.shape[2]), number_of_random_points)
        scattered_data = np.zeros((number_of_random_points, 1))
        parametric_data = np.zeros((number_of_random_points, 3))
        for i in range(number_of_random_points):
            scattered_data[i,0] = img_array[row_indices[i], col_indices[i], dep_indices[i]]
            parametric_data[i,0] = row_indices[i]
            parametric_data[i,1] = col_indices[i]
            parametric_data[i,2] = dep_indices[i]
        bspline_img = ants.fit_bspline_object_to_scattered_data(
            scattered_data, parametric_data,
            parametric_domain_origin=[0.0, 0.0, 0.0],
            parametric_domain_spacing=[1.0, 1.0, 1.0],
            parametric_domain_size = img.shape,
            number_of_fitting_levels=5, mesh_size=1)

    def test_fit_bspline_object_to_scattered_data_2d_displacement_field_example(self):
            img = ants.image_read( ants.get_ants_data("r16"))
            # smooth a single vector in the middle of the image
            scattered_data = np.reshape(np.asarray((10.0, 10.0)), (1, 2))
            parametric_data = np.reshape(np.asarray(
                (scattered_data[0, 0]/img.shape[0], scattered_data[0, 1]/img.shape[1])), (1, 2))
            bspline_field = ants.fit_bspline_object_to_scattered_data(
                scattered_data, parametric_data,
                parametric_domain_origin=[0.0, 0.0],
                parametric_domain_spacing=[1.0, 1.0],
                parametric_domain_size = img.shape,
                number_of_fitting_levels=7, mesh_size=1)

    def test_fit_bspline_object_to_scattered_data_3d_displacement_field_example(self):
            img = ants.image_read( ants.get_ants_data("mni"))
            # smooth a single vector in the middle of the image
            scattered_data = np.reshape(np.asarray((10.0, 10.0, 10.0)), (1, 3))
            parametric_data = np.reshape(np.asarray(
                (scattered_data[0, 0]/img.shape[0],
                 scattered_data[0, 1]/img.shape[1],
                 scattered_data[0, 2]/img.shape[2])), (1, 3))
            bspline_field = ants.fit_bspline_object_to_scattered_data(
                scattered_data, parametric_data,
                parametric_domain_origin=[0.0, 0.0, 0.0],
                parametric_domain_spacing=[1.0, 1.0, 1.0],
                parametric_domain_size = img.shape,
                number_of_fitting_levels=5, mesh_size=1)


class TestModule_get_ants_data(unittest.TestCase):
    def test_get_ants_data(self):
        for dataname in ants.get_ants_data(None):
            if dataname.endswith("nii.gz"):
                img = ants.image_read(dataname)

#    def test_get_ants_data_files(self):
#        datanames = ants.get_ants_data(None)
#        self.assertTrue(isinstance(datanames, list))
#        self.assertTrue(len(datanames) > 0)

    def test_get_ants_data2(self):
        for dataname in ants.get_data(None):
            if dataname.endswith("nii.gz"):
                img = ants.image_read(dataname)

#    def test_get_ants_data_files2(self):
#        datanames = ants.get_data(None)
#        self.assertTrue(isinstance(datanames, list))
#        self.assertTrue(len(datanames) > 0)


class TestModule_get_centroids(unittest.TestCase):
    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data("r16"))
        img3d = ants.image_read(ants.get_ants_data("mni")).resample_image((2, 2, 2))
        self.imgs = [img2d, img3d]

    def tearDown(self):
        pass

    def test_get_centroids_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        image = ants.threshold_image(image, 90, 120)
        image = ants.label_clusters(image, 10)
        cents = ants.get_centroids(image)


class TestModule_get_mask(unittest.TestCase):
    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data("r16"))
        img3d = ants.image_read(ants.get_ants_data("mni")).resample_image((2, 2, 2))
        self.imgs = [img2d, img3d]

    def tearDown(self):
        pass

    def test_get_mask_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        mask = ants.get_mask(image)


class TestModule_get_neighborhood(unittest.TestCase):
    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data("r16"))
        img3d = ants.image_read(ants.get_ants_data("mni")).resample_image((2, 2, 2))
        self.imgs = [img2d, img3d]

    def tearDown(self):
        pass

    def test_get_neighborhood_in_mask_example(self):
        img = ants.image_read(ants.get_ants_data("r16"))
        mask = ants.get_mask(img)
        mat = ants.get_neighborhood_in_mask(img, mask, radius=(2, 2))

        # image not ANTsImage
        with self.assertRaises(Exception):
            ants.get_neighborhood_in_mask(2, mask, radius=(2, 2))
        # mask not ANTsImage
        with self.assertRaises(Exception):
            ants.get_neighborhood_in_mask(img, 2, radius=(2, 2))
        # radius not right length
        with self.assertRaises(Exception):
            ants.get_neighborhood_in_mask(img, 2, radius=(2, 2, 2, 2))

        # radius is just a float/int
        mat = ants.get_neighborhood_in_mask(img, mask, radius=2)

        # boundary condition == 'image'
        mat = ants.get_neighborhood_in_mask(
            img, mask, radius=(2, 2), boundary_condition="image"
        )
        # boundary condition == 'mean'
        mat = ants.get_neighborhood_in_mask(
            img, mask, radius=(2, 2), boundary_condition="mean"
        )

        # spatial info
        mat = ants.get_neighborhood_in_mask(img, mask, radius=(2, 2), spatial_info=True)

        # get_gradient
        mat = ants.get_neighborhood_in_mask(img, mask, radius=(2, 2), get_gradient=True)

    def test_get_neighborhood_at_voxel_example(self):
        img = ants.image_read(ants.get_ants_data("r16"))
        center = (2, 2)
        radius = (3, 3)
        retval = ants.get_neighborhood_at_voxel(img, center, radius)

        # image not ANTsImage
        with self.assertRaises(Exception):
            ants.get_neighborhood_at_voxel(2, center, radius)
        # wrong center length
        with self.assertRaises(Exception):
            ants.get_neighborhood_at_voxel(img, (2, 2, 2, 2, 2), radius)
        # wrong radius length
        with self.assertRaises(Exception):
            ants.get_neighborhood_at_voxel(img, center, (2, 2, 2, 2))

    def test_get_neighborhood_at_voxel_radius(self):
        img = ants.image_read(ants.get_ants_data("r16"))
        arr = img.numpy()
        # Centers and returned indices use NumPy's zero-based convention.
        retval = ants.get_neighborhood_at_voxel(img, (100, 100), (1, 2))
        self.assertEqual(retval["values"].shape, (15,))
        self.assertEqual(retval["indices"].shape, (15, 2))
        nptest.assert_allclose(retval["values"],
                               arr[99:102, 98:103].flatten(order="F"))
        nptest.assert_allclose(retval["indices"][0], [99, 98])
        nptest.assert_allclose(retval["indices"][-1], [101, 102])

        # numpy radius and zero radius
        retval = ants.get_neighborhood_at_voxel(img, (100, 100), np.array([0, 0]))
        nptest.assert_allclose(retval["values"], [arr[100, 100]])

        img3d = ants.image_read(ants.get_ants_data("mni"))
        retval = ants.get_neighborhood_at_voxel(img3d, (50, 60, 70), (1, 1, 1))
        nptest.assert_allclose(retval["values"],
                               img3d.numpy()[49:52, 59:62, 69:72].flatten(order="F"))

        with self.assertRaises(ValueError):
            ants.get_neighborhood_at_voxel(img, (100, 100), (-1, 1))
        with self.assertRaises(ValueError):
            ants.get_neighborhood_at_voxel(img, (100, 100), (1.5, 1))

    def test_neighborhood_zero_based_indices_and_physical_points(self):
        for dimension in (2, 3):
            shape = (5,) * dimension
            data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 10
            direction = np.eye(dimension)
            direction[:2, :2] = [[0, -1], [1, 0]]
            img = ants.from_numpy(data, origin=tuple(range(10, 10 + dimension)),
                                  spacing=tuple(range(2, 2 + dimension)), direction=direction)
            centers = [(0,) * dimension, (2,) * dimension, (4,) * dimension]
            for center in centers:
                with self.subTest(dimension=dimension, center=center):
                    result = ants.get_neighborhood_at_voxel(img, center, (0,) * dimension)
                    nptest.assert_array_equal(result['indices'], [center])
                    nptest.assert_array_equal(result['values'], [data[center]])
                    point = np.asarray(img.origin) + direction @ (np.asarray(center) * img.spacing)
                    physical = ants.get_neighborhood_at_voxel(
                        img, center, (0,) * dimension, physical_coordinates=True)
                    nptest.assert_allclose(physical['indices'], [point])
                    nptest.assert_array_equal(physical['values'], result['values'])

                    mask_data = np.zeros(shape, dtype=np.float32)
                    mask_data[center] = 1
                    mask = img.new_image_like(mask_data)
                    result = ants.get_neighborhood_in_mask(img, mask, 0, spatial_info=True)
                    nptest.assert_array_equal(result['indices'], [center])
                    nptest.assert_array_equal(result['values'], [[data[center]]])
                    nptest.assert_array_equal(result['offsets'], np.zeros((1, dimension)))
                    physical = ants.get_neighborhood_in_mask(
                        img, mask, 0, spatial_info=True, physical_coordinates=True)
                    nptest.assert_allclose(physical['indices'], [point])
                    nptest.assert_array_equal(physical['values'], result['values'])

    def test_neighborhood_physical_offsets_include_direction(self):
        for dimension in (2, 3, 4):
            for rotated in (False, True):
                with self.subTest(dimension=dimension, rotated=rotated):
                    shape = (5,) * dimension
                    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
                    direction = np.eye(dimension)
                    if rotated:
                        angle = 0.4
                        direction[:2, :2] = [[np.cos(angle), -np.sin(angle)],
                                             [np.sin(angle), np.cos(angle)]]
                        if dimension > 2:
                            direction[-1, -1] = -1
                    img = ants.from_numpy(data, origin=tuple(range(10, 10 + dimension)),
                                          spacing=tuple(range(2, 2 + dimension)),
                                          direction=direction)
                    center = (2,) * dimension
                    mask_data = np.zeros(shape, dtype=np.float32)
                    mask_data[center] = 1
                    mask = img.new_image_like(mask_data)
                    radius = (1, 2) + (1,) * (dimension - 2)
                    index = ants.get_neighborhood_in_mask(
                        img, mask, radius, spatial_info=True, boundary_condition='image')
                    physical = ants.get_neighborhood_in_mask(
                        img, mask, radius, spatial_info=True, boundary_condition='image',
                        physical_coordinates=True)
                    expected = (direction @ (index['offsets'] * img.spacing).T).T
                    nptest.assert_allclose(physical['offsets'], expected, atol=1e-6)
                    neighbors = ants.get_neighborhood_at_voxel(
                        img, center, radius, physical_coordinates=True)
                    nptest.assert_allclose(physical['indices'][0] + physical['offsets'],
                                           neighbors['indices'], atol=1e-5)
                    nptest.assert_array_equal(physical['values'], index['values'])
                    nptest.assert_array_equal(physical['values'][:, 0], neighbors['values'])

    def test_neighborhood_gradients_do_not_depend_on_corner_mask(self):
        for dimension in (2, 3, 4):
            shape = (7,) * dimension
            slopes = np.arange(1, dimension + 1, dtype=np.float32)
            data = np.sum(np.indices(shape) * slopes.reshape((-1,) + (1,) * dimension), axis=0)
            img = ants.from_numpy(data.astype(np.float32))
            centers = [(2,) * dimension, (4,) * dimension]
            mask_data = np.zeros(shape, dtype=np.float32)
            for center in centers:
                mask_data[center] = 1
            mask = img.new_image_like(mask_data)
            full_mask = img.new_image_like(np.ones(shape, dtype=np.float32))
            full = ants.get_neighborhood_in_mask(img, full_mask, 1, get_gradient=True)
            columns = [np.ravel_multi_index(center, shape, order='F') for center in centers]
            expected = np.repeat(slopes[:, None], len(centers), axis=1)
            for boundary in (None, 'image', 'mean'):
                with self.subTest(dimension=dimension, boundary=boundary):
                    result = ants.get_neighborhood_in_mask(
                        img, mask, 1, get_gradient=True, boundary_condition=boundary)
                    nptest.assert_allclose(result['gradients'], expected)
                    nptest.assert_allclose(result['gradients'], full['gradients'][:, columns])
                    values = ants.get_neighborhood_in_mask(
                        img, mask, 1, boundary_condition=boundary)
                    nptest.assert_allclose(result['values'], values, equal_nan=True)

    def test_neighborhood_small_positive_masks_match_binary_masks(self):
        for dimension in (2, 3, 4):
            shape = (5,) * dimension
            data = (np.indices(shape).sum(axis=0) + 10).astype(np.float32)
            img = ants.from_numpy(data)
            for small in (np.finfo(np.float32).tiny, 1e-7, 1e-6):
                for pattern in ('all', 'mixed'):
                    mask_data = np.full(shape, small, dtype=np.float32)
                    if pattern == 'mixed':
                        mask_data.fill(0)
                        mask_data[(0,) * dimension] = -1
                        mask_data[(1,) * dimension] = small
                        mask_data[(2,) * dimension] = 1e-6
                        mask_data[(3,) * dimension] = 1
                    mask = img.new_image_like(mask_data)
                    binary_mask = img.new_image_like((mask_data > 0).astype(np.float32))
                    count = np.count_nonzero(mask_data > 0)
                    for radius in (0, 1):
                        with self.subTest(dimension=dimension, small=small,
                                          pattern=pattern, radius=radius):
                            values = ants.get_neighborhood_in_mask(img, mask, radius)
                            spatial = ants.get_neighborhood_in_mask(
                                img, mask, radius, spatial_info=True)
                            gradient = ants.get_neighborhood_in_mask(
                                img, mask, radius, get_gradient=True)
                            reference = ants.get_neighborhood_in_mask(
                                img, binary_mask, radius, get_gradient=True)
                            self.assertEqual(values.shape, ((2 * radius + 1) ** dimension, count))
                            self.assertEqual(gradient['gradients'].shape, (dimension, count))
                            nptest.assert_allclose(values, spatial['values'], equal_nan=True)
                            nptest.assert_allclose(values, gradient['values'], equal_nan=True)
                            nptest.assert_allclose(values, reference['values'], equal_nan=True)
                            nptest.assert_allclose(gradient['gradients'], reference['gradients'])
                            if radius == 0:
                                expected = data.ravel(order='F')[mask_data.ravel(order='F') > 0]
                                nptest.assert_array_equal(values, expected[None, :])

    def test_get_neighborhood_at_voxel_kernel_array(self):
        img = ants.image_read(ants.get_ants_data("r16"))
        arr = img.numpy()
        # cross-shaped kernel: center plus its 4-neighbors
        kernel = np.zeros((3, 3))
        kernel[1, :] = 1
        kernel[:, 1] = 1
        retval = ants.get_neighborhood_at_voxel(img, (100, 100), kernel)
        expected = {(99, 100), (101, 100), (100, 99), (100, 101), (100, 100)}
        got = {tuple(int(i) for i in idx) for idx in retval["indices"]}
        self.assertEqual(got, expected)
        for value, idx in zip(retval["values"], retval["indices"]):
            self.assertEqual(value, arr[int(idx[0]), int(idx[1])])

        # asymmetric kernel picks the voxel along the first axis
        kernel = np.zeros((3, 3))
        kernel[2, 1] = 1
        retval = ants.get_neighborhood_at_voxel(img, (100, 100), kernel)
        nptest.assert_allclose(retval["indices"], [[101, 100]])
        nptest.assert_allclose(retval["values"], [arr[101, 100]])

        with self.assertRaises(ValueError):
            ants.get_neighborhood_at_voxel(img, (100, 100), np.ones((2, 3)))


class TestModule_image_similarity(unittest.TestCase):
    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data("r16"))
        img3d = ants.image_read(ants.get_ants_data("mni")).resample_image((2, 2, 2))
        self.imgs = [img2d, img3d]

    def tearDown(self):
        pass

    def test_image_similarity_example(self):
        x = ants.image_read(ants.get_ants_data("r16"))
        y = ants.image_read(ants.get_ants_data("r30"))
        metric = ants.image_similarity(x, y, metric_type="MeanSquares")
        self.assertTrue(metric > 0)


class TestModule_image_to_cluster_images(unittest.TestCase):
    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data("r16"))
        img3d = ants.image_read(ants.get_ants_data("mni")).resample_image((2, 2, 2))
        self.imgs = [img2d, img3d]

    def tearDown(self):
        pass

    def test_image_to_cluster_images_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        image = ants.threshold_image(image, 1, 1e15)
        image_cluster_list = ants.image_to_cluster_images(image)


class TestModule_label_clusters(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_label_clusters_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        timageFully = ants.label_clusters(image, 10, 128, 150, True)
        timageFace = ants.label_clusters(image, 10, 128, 150, False)


class TestModule_label_image_centroids(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_label_image_centroids(self):
        image = ants.from_numpy(
            np.asarray([[[0, 2], [1, 3]], [[4, 6], [5, 7]]]).astype("float32")
        )
        labels = ants.label_image_centroids(image)
        self.assertEqual(len(labels['labels']), 7)

        # Test non-sequential labels
        image = ants.from_numpy(
            np.asarray([[[0, 2], [2, 2]], [[2, 0], [5, 0]]]).astype("float32")
        )

        labels = ants.label_image_centroids(image)
        self.assertTrue(len(labels['labels']) == 2)
        self.assertTrue(labels['labels'][1] == 5)
        # label 2 is at [0,0,1], [0,1,0], [0,1,1] and [1,0,0]
        self.assertTrue(np.allclose(labels['vertices'][0], [0.25, 0.5, 0.5], atol=1e-5))
        # With convex = False, the centroid position should change
        labels = ants.label_image_centroids(image, convex=False)
        self.assertTrue(np.allclose(labels['vertices'][0], [0.0, 1.0, 1.0], atol=1e-5))
        # single point unchanged: label 5 is at [1,1,0]
        self.assertTrue(np.allclose(labels['vertices'][1], [1.0, 1.0, 0.0], atol=1e-5))

    def test_label_image_centroids_match_label_stats(self):
        arr = np.zeros((10, 12, 14), dtype="float32")
        arr[1:3, 2:5, 9:12] = 1
        arr[6:9, 8:11, 0:2] = 2
        image = ants.from_numpy(arr)
        labels = ants.label_image_centroids(image)
        nptest.assert_allclose(labels['vertices'], [[1.5, 3.0, 10.0], [7.0, 9.0, 0.5]])

        image.set_spacing((2.0, 3.0, 4.0))
        image.set_origin((10.0, 20.0, 30.0))
        image.set_direction(np.diag([-1.0, 1.0, -1.0]))
        stats = ants.label_stats(image, image)
        stats = stats[stats['LabelValue'] > 0]
        labels = ants.label_image_centroids(image, physical=True)
        nptest.assert_allclose(labels['vertices'], stats[['x', 'y', 'z']].to_numpy())

    def test_label_image_centroids_2d(self):
        arr = np.zeros((6, 9), dtype="float32")
        arr[1:3, 4:9] = 3
        labels = ants.label_image_centroids(ants.from_numpy(arr))
        nptest.assert_allclose(labels['labels'], [3])
        nptest.assert_allclose(labels['vertices'], [[1.5, 6.0]])


class TestModule_label_overlap_measures(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_label_overlap_measures(self):
        r16 = ants.image_read( ants.get_ants_data('r16') )
        r64 = ants.image_read( ants.get_ants_data('r64') )
        s16 = ants.kmeans_segmentation( r16, 3 )['segmentation']
        s64 = ants.kmeans_segmentation( r64, 3 )['segmentation']
        stats = ants.label_overlap_measures(s16, s64)


class TestModule_label_stats(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_label_stats_example(self):
        image = ants.image_read(ants.get_ants_data("r16"), 2)
        image = ants.resample_image(image, (64, 64), 1, 0)
        segs1 = ants.kmeans_segmentation(image, 3)
        stats = ants.label_stats(image, segs1["segmentation"])


class TestModule_labels_to_matrix(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_labels_to_matrix_example(self):
        fi = ants.image_read(ants.get_ants_data("r16")).resample_image((60, 60), 1, 0)
        mask = ants.get_mask(fi)
        labs = ants.kmeans_segmentation(fi, 3)["segmentation"]
        labmat = ants.labels_to_matrix(labs, mask)


class TestModule_make_points_image(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_make_points_image_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        points = np.array([[102,  76],[134, 129]])
        points_image = ants.make_points_image(points, image, radius=5)
        stats = ants.label_stats(image, points_image)
        self.assertTrue(np.allclose(stats['Volume'].to_numpy()[1:3], 97.0, atol=1e-5))
        self.assertTrue(np.allclose(stats['x'].to_numpy()[1:3], points[:,0], atol=1e-5))
        self.assertTrue(np.allclose(stats['y'].to_numpy()[1:3], points[:,1], atol=1e-5))

        points = np.array([[102,  76,  50],[134, 129,  50]])
        # Shouldn't allow 3D points on a 2D image
        with self.assertRaises(Exception):
            points_image = ants.make_points_image(image, points, radius=3)

    def test_make_points_image_nearest_voxel(self):
        image = ants.make_image((10, 10), 0)
        image.set_spacing((2.0, 3.0))
        image.set_origin((10.0, -5.0))
        # continuous indices (3.55, 3.2), (-0.15, 2), (-0.55, 5), (4.8, 9.6)
        points = np.array([[17.1, 4.6], [9.7, 1.0], [8.9, 10.0], [19.6, 23.8]])
        points_image = ants.make_points_image(points, image, radius=0)
        arr = points_image.numpy()
        self.assertEqual(arr[4, 3], 1)
        # inside the first voxel, which covers continuous index [-0.5, 0.5)
        self.assertEqual(arr[0, 2], 2)
        # outside the image: dropped instead of clamped to the edge
        self.assertEqual(np.count_nonzero(arr), 2)

    def test_make_points_image_4d(self):
        image = ants.make_image((5, 5, 5, 5), 0)
        points_image = ants.make_points_image(np.array([[1.0, 2.0, 3.0, 4.0]]), image, radius=0)
        nptest.assert_array_equal(np.argwhere(points_image.numpy() > 0), [[1, 2, 3, 4]])


class TestModule_mask_image(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_mask_image_example(self):
        myimage = ants.image_read(ants.get_ants_data("r16"))
        mask = ants.get_mask(myimage)
        myimage_mask = ants.mask_image(myimage, mask, (2, 3))
        self.assertTrue(myimage_mask.sum() == 0)
        seg = ants.kmeans_segmentation(myimage, 3)
        myimage_mask = ants.mask_image(myimage, seg["segmentation"], (1, 3))
        self.assertTrue(myimage_mask.sum() == myimage[seg["segmentation"] == 1].sum() + myimage[seg["segmentation"] == 3].sum())

    def test_mask_imag_binarize(self):
        myimage = ants.image_read(ants.get_ants_data("r16"))
        mask = ants.get_mask(myimage)
        seg = ants.kmeans_segmentation(myimage, 3)
        myimage_binarize = ants.mask_image(myimage, seg["segmentation"], (2, 3), binarize=True)
        self.assertTrue(myimage_binarize.max() == 1)
        self.assertTrue(myimage_binarize.sum() == np.sum(seg["segmentation"].numpy() >= 2))


class TestModule_mni2tal(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_mni2tal_example(self):
        res = ants.mni2tal((10, 12, 14))
        np.testing.assert_allclose(res, [-9.9, -10.9816, 13.4466], atol=1e-12)

    def test_mni2tal_below_ac(self):
        res = ants.mni2tal((10, 12, -14))
        np.testing.assert_allclose(res, [-9.9, -12.2136, -11.164], atol=1e-12)

    def test_mni2tal_no_double_transform_near_zero_z(self):
        # LPS (10, -100, 1) -> RAS (-10, 100, 1), where z >= 0 initially
        # but transformed z is negative (-3.9311). Must not enter the z < 0 branch.
        xin = [10, -100, 1]
        res = ants.mni2tal(xin)
        np.testing.assert_allclose(res, [-9.9, 96.926, -3.9311], atol=1e-12)
        self.assertEqual(xin, [10, -100, 1])


class TestModule_morphology(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_morphology(self):
        fi = ants.image_read(ants.get_ants_data("r16"))
        mask = ants.get_mask(fi)
        dilated_ball = ants.morphology(
            mask, operation="dilate", radius=3, mtype="binary", shape="ball"
        )
        eroded_box = ants.morphology(
            mask, operation="erode", radius=3, mtype="binary", shape="box"
        )
        opened_annulus = ants.morphology(
            mask,
            operation="open",
            radius=5,
            mtype="binary",
            shape="annulus",
            thickness=2,
        )

        ## --- ##
        mtype = "binary"
        mask = mask.clone()
        for operation in {"dilate", "erode", "open", "close"}:
            for shape in {"ball", "box", "cross", "annulus", "polygon"}:
                morph = ants.morphology(
                    mask, operation=operation, radius=3, mtype=mtype, shape=shape
                )
                self.assertTrue(isinstance(morph, ants.core.ants_image.ANTsImage))
        # invalid operation
        with self.assertRaises(Exception):
            ants.morphology(
                mask, operation="invalid-operation", radius=3, mtype=mtype, shape=shape
            )

        mtype = "grayscale"
        img = ants.image_read(ants.get_ants_data("r16"))
        for operation in {"dilate", "erode", "open", "close"}:
            morph = ants.morphology(img, operation=operation, radius=3, mtype=mtype)
            self.assertTrue(isinstance(morph, ants.core.ants_image.ANTsImage))
        # invalid operation
        with self.assertRaises(Exception):
            ants.morphology(
                img, operation="invalid-operation", radius=3, mtype="grayscale"
            )

        # invalid morphology type
        with self.assertRaises(Exception):
            ants.morphology(
                img, operation="dilate", radius=3, mtype="invalid-morphology"
            )

        # invalid shape
        with self.assertRaises(Exception):
            ants.morphology(
                mask,
                operation="dilate",
                radius=3,
                mtype="binary",
                shape="invalid-shape",
            )


class TestModule_ndimage_to_list(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_ndimage_to_list(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        image2 = ants.image_read(ants.get_ants_data("r64"))
        ants.set_spacing(image, (2, 2))
        ants.set_spacing(image2, (2, 2))
        imageTar = ants.make_image((*image2.shape, 2))
        ants.set_spacing(imageTar, (2, 2, 2))
        image3 = ants.list_to_ndimage(imageTar, [image, image2])
        self.assertEqual(image3.dimension, 3)
        ants.set_direction(image3, np.eye(3) * 2)
        images_unmerged = ants.ndimage_to_list(image3)
        self.assertEqual(len(images_unmerged), 2)
        self.assertEqual(images_unmerged[0].dimension, 2)


class TestModule_simulate_displacement_field(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_simulate_exponential_displacement_field_2d(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        exp_field = ants.simulate_displacement_field(image, field_type="exponential")

    def test_simulate_bspline_displacement_field_2d(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        bsp_field = ants.simulate_displacement_field(image, field_type="bspline")


class TestModule_smooth_image(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_smooth_image_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        simage = ants.smooth_image(image, (1.2, 1.5))

    def test_smooth_image_sigma_types(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        expected = ants.smooth_image(image, 1.25, sigma_in_physical_coordinates=True)
        for sigma in [np.float32(1.25), [1.25], (1.25,) * image.dimension, [1.25] * image.dimension,
                      np.full(image.dimension, 1.25)]:
            assert_same_image(ants.smooth_image(image, sigma, sigma_in_physical_coordinates=True), expected)

        # Set spacing so that sigma in physical coordinates is different from sigma in voxel coordinates
        image.set_spacing((2.0, 3.0))
        physical = ants.smooth_image(image, 1.25, sigma_in_physical_coordinates=True)
        voxel = ants.smooth_image(image, 1.25, sigma_in_physical_coordinates=False)
        self.assertFalse(np.allclose(physical.numpy(), voxel.numpy()))

class TestModule_threshold_image(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_threshold_image_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        timage = ants.threshold_image(image, 0.5, 1e15)


class TestModule_weingarten_image_curvature(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_weingarten_image_curvature_example(self):
        image = ants.image_read(ants.get_ants_data("mni")).resample_image((3, 3, 3))
        imagecurv = ants.weingarten_image_curvature(image)

        image2 = ants.image_read(ants.get_ants_data("r16")).resample_image((2, 2))
        imagecurv2 = ants.weingarten_image_curvature(image2)


class TestModule_scalar_rgb_vector(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test1(self):
        import ants
        import numpy as np

        # this fails because ConvertScalarImageToRGB is not wrapped
        img = ants.image_read(ants.get_data("r16"), pixeltype="unsigned char")
        # img_rgb = img.scalar_to_rgb()
        # img_vec = img_rgb.rgb_to_vector()

        # rgb_arr = img_rgb.numpy()
        # vec_arr = img_vec.numpy()
        print(np.allclose(img.numpy(), img.numpy()))

    def test2(self):
        import ants
        import numpy as np

        rgb_img = ants.from_numpy(
            np.random.randint(0, 255, (20, 20, 3)).astype("uint8"), is_rgb=True
        )
        vec_img = rgb_img.rgb_to_vector()
        print(ants.allclose(rgb_img, vec_img))

        vec_img = ants.from_numpy(
            np.random.randint(0, 255, (20, 20, 3)).astype("uint8"), has_components=True
        )
        rgb_img = vec_img.vector_to_rgb()
        print(ants.allclose(rgb_img, vec_img))


class TestAverageImages(unittest.TestCase):
    @staticmethod
    def binary_inputs(shape):
        # Nested solid regions are unchanged by radius-one closing and give
        # independently known overlap counts of zero, one, two, and three.
        arrays = []
        for border in (2, 4, 6):
            values = np.zeros(shape, dtype=np.uint8)
            values[(slice(border, -border),) * len(shape)] = 1
            arrays.append(values)
        return [ants.from_numpy(values) for values in arrays], np.stack(arrays)

    def test_return_sum_image_requires_mask(self):
        images, _ = self.binary_inputs((20, 22))
        with self.assertRaisesRegex(ValueError, 'return_sum_image requires a mask'):
            ants.average_images(images, return_sum_image=True)

    def test_return_sum_image_preserves_average(self):
        for shape in ((20, 22), (16, 18, 20)):
            images, values = self.binary_inputs(shape)
            expected_overlap = values.sum(axis=0)
            for normalize in (False, True):
                for mask in (0, 1):
                    with self.subTest(shape=shape, normalize=normalize, mask=mask):
                        options = dict(normalize=normalize, mask=mask, sum_image_threshold=2)
                        average = ants.average_images(images, **options)
                        returned_average, overlap = ants.average_images(
                            images, return_sum_image=True, **options)
                        assert_same_image(returned_average, average)
                        nptest.assert_array_equal(overlap.numpy(), expected_overlap)

    def test_integer_input_returns_float_average(self):
        for dtype in (np.uint8, np.uint32):
            first = np.array([[0, 1, 0], [1, 0, 1]], dtype=dtype)
            second = np.ones_like(first)
            images = [ants.from_numpy(first), ants.from_numpy(second)]
            for normalize in (False, True):
                with self.subTest(dtype=dtype, normalize=normalize):
                    average = ants.average_images(images, normalize=normalize)
                    self.assertEqual(average.pixeltype, 'float')
                    self.assertEqual(average.numpy().dtype, np.float32)
                    if normalize:
                        expected = (first / first.mean() + second / second.mean()) / 2
                    else:
                        expected = (first.astype(np.float32) + second) / 2
                    nptest.assert_allclose(average.numpy(), expected)

    def test_binary_mask_normalization_and_overlap_threshold(self):
        for shape in ((20, 22), (16, 18, 20)):
            images, values = self.binary_inputs(shape)
            expected_overlap = values.sum(axis=0)
            nptest.assert_array_equal(np.unique(expected_overlap), [0, 1, 2, 3])
            for normalize in (False, True):
                if normalize:
                    means = values.mean(axis=tuple(range(1, values.ndim)), keepdims=True)
                    intensity_sum = (values / means).sum(axis=0)
                for threshold in (1, 2, 3, 4):
                    with self.subTest(shape=shape, normalize=normalize, threshold=threshold):
                        average, overlap = ants.average_images(
                            images, normalize=normalize, mask=1,
                            sum_image_threshold=threshold, return_sum_image=True)
                        included = expected_overlap >= threshold
                        expected = np.zeros(shape, dtype=np.float32)
                        if normalize:
                            expected[included] = intensity_sum[included] / expected_overlap[included]
                        else:
                            # Every contributing binary foreground voxel is 1,
                            # regardless of how many images cover the location.
                            expected[included] = 1
                        nptest.assert_array_equal(overlap.numpy(), expected_overlap)
                        nptest.assert_allclose(average.numpy(), expected, rtol=1e-6, atol=1e-6)
                        nptest.assert_array_equal(average.numpy()[~included], 0)
                        self.assertTrue(np.isfinite(average.numpy()).all())

    def test_fractional_foreground_excludes_other_images_background(self):
        # Two well-separated levels per image make Otsu predictable. Nonzero
        # backgrounds expose contributions incorrectly added outside each mask.
        foreground = np.array([2.5, 4.75, 8.25], dtype=np.float32)
        background = np.array([0.125, 0.25, 0.375], dtype=np.float32)
        for shape in ((20, 22), (16, 18, 20)):
            _, masks = self.binary_inputs(shape)
            arrays = [np.where(region, fg, bg).astype(np.float32)
                      for region, fg, bg in zip(masks, foreground, background)]
            images = [ants.from_numpy(values) for values in arrays]
            expected_overlap = masks.sum(axis=0)
            for normalize in (False, True):
                levels = foreground.astype(np.float64)
                if normalize:
                    levels /= np.array([values.mean(dtype=np.float64) for values in arrays])
                # The nested regions have contributors {0}, {0,1}, or {0,1,2}.
                by_overlap = np.array([0, levels[0], levels[:2].mean(), levels.mean()])
                for mask in (0, 1):
                    for threshold in (1, 2, 3, 4):
                        with self.subTest(shape=shape, normalize=normalize,
                                          mask=mask, threshold=threshold):
                            average, overlap = ants.average_images(
                                images, normalize=normalize, mask=mask,
                                sum_image_threshold=threshold, return_sum_image=True)
                            expected = by_overlap[expected_overlap]
                            expected[expected_overlap < threshold] = 0
                            nptest.assert_array_equal(overlap.numpy(), expected_overlap)
                            nptest.assert_allclose(average.numpy(), expected, rtol=1e-6, atol=1e-6)
                            nptest.assert_array_equal(
                                average.numpy()[expected_overlap < threshold], 0)
                            self.assertTrue(np.isfinite(average.numpy()).all())


class TestRandom(unittest.TestCase):
    def setUp(self):
        pass
    def tearDown(self):
        pass

    def test_bspline_field(self):
        points = np.array([[-50, -50]])
        deltas = np.array([[10, 10]])
        bspline_field = ants.fit_bspline_displacement_field(
        displacement_origins=points, displacements=deltas,
        origin=[0.0, 0.0], spacing=[1.0, 1.0], size=[100, 100],
        direction=np.array([[-1, 0], [0, -1]]),
        number_of_fitting_levels=4, mesh_size=(1, 1))

    def test_bspline_field_displacement_weights(self):
        # two nearby points with opposite displacements: the field between them follows the heavier one
        origins = np.array([[30.0, 32.0], [34.0, 32.0]])
        deltas = np.array([[6.0, 0.0], [-6.0, 0.0]])
        def u_x(weights):
            field = ants.fit_bspline_displacement_field(
                displacement_origins=origins, displacements=deltas, displacement_weights=weights,
                origin=[0.0, 0.0], spacing=[1.0, 1.0], size=[64, 64], direction=np.eye(2),
                number_of_fitting_levels=3, mesh_size=1, enforce_stationary_boundary=False)
            return field.numpy()[32, 32, 0]
        self.assertGreater(u_x(np.array([1.0, 1e-3])), 1)
        self.assertLess(u_x(np.array([1e-3, 1.0])), -1)
        self.assertAlmostEqual(u_x(None), u_x(np.ones(2)))

    def test_bspline_rasterization_skips_outside_points(self):
        for dimension in (2, 3):
            origin = np.arange(dimension, dtype=float) + 10.0
            spacing = np.arange(dimension, dtype=float) + 2.0
            size = np.arange(dimension) + 8
            direction = np.eye(dimension)
            direction[:2, :2] = [[0, -1], [1, 0]]
            center = (size - 1) / 2.0
            def fit(indices, deltas, weights):
                return ants.fit_bspline_displacement_field(
                    displacement_origins=origin + (indices * spacing) @ direction.T,
                    displacements=deltas, displacement_weights=weights,
                    origin=origin, spacing=spacing, size=size,
                    direction=direction, rasterize_points=True,
                    number_of_fitting_levels=1,
                    enforce_stationary_boundary=False)
            expected = fit(center[None, :], np.ones((1, dimension)), np.array([2.5]))
            for axis in range(dimension):
                for coordinate in (-100.0, -0.51, size[axis] - 0.49, 100.0):
                    with self.subTest(dimension=dimension, axis=axis,
                                      coordinate=coordinate):
                        outside = center.copy()
                        outside[axis] = coordinate
                        indices = np.stack([center, outside])
                        deltas = np.stack([np.ones(dimension), np.full(dimension, 100.0)])
                        with self.assertWarnsRegex(
                                UserWarning, 'Skipped 1 / 2 scattered points outside the B-spline domain') as caught:
                            actual = fit(indices, deltas, np.array([2.5, 100.0]))
                        self.assertEqual(len(caught.warnings), 1)
                        nptest.assert_allclose(actual.numpy(), expected.numpy())

    def test_bspline_rasterization_skip_threshold(self):
        for dimension in (2, 3):
            valid = np.full((1, dimension), 3.0)
            def fit(points):
                return ants.fit_bspline_displacement_field(
                    displacement_origins=points,
                    displacements=np.ones_like(points),
                    origin=np.zeros(dimension), spacing=np.ones(dimension),
                    size=np.full(dimension, 8), direction=np.eye(dimension),
                    rasterize_points=True, number_of_fitting_levels=1,
                    enforce_stationary_boundary=False)
            expected = fit(valid)
            with self.subTest(dimension=dimension, skipped='exactly 80%'):
                points = np.concatenate([valid, np.full((4, dimension), -100.0)])
                with self.assertWarnsRegex(UserWarning, 'Skipped 4 / 5 scattered points') as caught:
                    actual = fit(points)
                self.assertEqual(len(caught.warnings), 1)
                nptest.assert_allclose(actual.numpy(), expected.numpy())
            for skipped, points in (
                    (5, np.concatenate([valid, np.full((5, dimension), -100.0)])),
                    (6, np.full((6, dimension), -100.0))):
                with self.subTest(dimension=dimension, skipped=skipped):
                    with self.assertRaisesRegex(
                            ValueError, 'Skipped %i / 6 scattered points.*More than 80%%' % skipped):
                        fit(points)

    def test_bspline_rasterization_uses_rounded_boundary_indices(self):
        for dimension in (2, 3):
            origin = np.arange(dimension, dtype=float) + 10.0
            spacing = np.arange(dimension, dtype=float) + 2.0
            size = np.arange(dimension) + 8
            direction = np.eye(dimension)
            direction[:2, :2] = [[0, -1], [1, 0]]
            # Points slightly outside the voxel-center range still rasterize
            # into the first/last voxels. Compare with those voxel centers.
            indices = np.stack([np.full(dimension, -0.49), size - 0.51])
            deltas = np.stack([np.ones(dimension), -np.ones(dimension)])
            def fit(indices):
                return ants.fit_bspline_displacement_field(
                    displacement_origins=origin + (indices * spacing) @ direction.T,
                    displacements=deltas, origin=origin, spacing=spacing,
                    size=size, direction=direction, rasterize_points=True,
                    number_of_fitting_levels=1,
                    enforce_stationary_boundary=False)
            with self.subTest(dimension=dimension):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    actual = fit(indices)
                self.assertEqual(len(caught), 0)
                expected = fit(np.stack([np.zeros(dimension), size - 1]))
                self.assertEqual(actual.shape, tuple(size))
                self.assertEqual(actual.components, dimension)
                nptest.assert_allclose(actual.origin, origin)
                nptest.assert_allclose(actual.spacing, spacing)
                nptest.assert_allclose(actual.direction, direction)
                nptest.assert_allclose(actual.numpy(), expected.numpy())
                self.assertTrue(np.isfinite(actual.numpy()).all())
                self.assertGreater(np.abs(actual.numpy()).max(), 0)

    def test_bspline_scattered_skips_outside_points(self):
        # Without rasterization, the domain is continuous indices [0, size-1].
        for dimension in (2, 3):
            origin = np.arange(dimension, dtype=float) + 10.0
            spacing = np.arange(dimension, dtype=float) + 2.0
            size = np.arange(dimension) + 8
            direction = np.eye(dimension)
            direction[:2, :2] = [[0, -1], [1, 0]]
            center = (size - 1) / 2.0
            for stationary in (False, True):
                def fit(indices, deltas, weights):
                    return ants.fit_bspline_displacement_field(
                        displacement_origins=origin + (indices * spacing) @ direction.T,
                        displacements=deltas, displacement_weights=weights,
                        origin=origin, spacing=spacing, size=size,
                        direction=direction, rasterize_points=False,
                        number_of_fitting_levels=1,
                        enforce_stationary_boundary=stationary)
                expected = fit(center[None, :], np.ones((1, dimension)), np.array([2.5]))
                for axis in range(dimension):
                    # -0.3 and size-0.7 used to raise an ITK RuntimeError;
                    # -100 and 100 used to be dropped silently.
                    for coordinate in (-100.0, -0.3, size[axis] - 0.7, 100.0):
                        with self.subTest(dimension=dimension, stationary=stationary,
                                          axis=axis, coordinate=coordinate):
                            outside = center.copy()
                            outside[axis] = coordinate
                            indices = np.stack([center, outside])
                            deltas = np.stack([np.ones(dimension), np.full(dimension, 100.0)])
                            with self.assertWarnsRegex(
                                    UserWarning, 'Skipped 1 / 2 scattered points outside the B-spline domain') as caught:
                                actual = fit(indices, deltas, np.array([2.5, 100.0]))
                            self.assertEqual(len(caught.warnings), 1)
                            nptest.assert_allclose(actual.numpy(), expected.numpy())
            with self.subTest(dimension=dimension, case='first/last voxel centers'):
                indices = np.stack([np.zeros(dimension), size - 1.0, center])
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    fit(indices, np.ones((3, dimension)), np.ones(3))
                self.assertEqual(len(caught), 0)

    def test_bspline_inverse_tests_displaced_points(self):
        dimension = 2
        origins = np.array([[3.0, 3.0], [4.0, 4.0]])
        def fit(second_delta, rasterize, estimate_inverse):
            return ants.fit_bspline_displacement_field(
                displacement_origins=origins,
                displacements=np.array([[1.0, 1.0], second_delta]),
                origin=np.zeros(dimension), spacing=np.ones(dimension),
                size=np.full(dimension, 8), direction=np.eye(dimension),
                rasterize_points=rasterize, number_of_fitting_levels=1,
                enforce_stationary_boundary=False,
                estimate_inverse=estimate_inverse)
        # Displaced points at -96 (dropped silently by ITK before) and at
        # -0.3 (ITK RuntimeError before).
        for second_delta in ([-100.0, 0.0], [-4.3, 0.0]):
            for rasterize in (True, False):
                with self.subTest(second_delta=second_delta, rasterize=rasterize):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        fit(second_delta, rasterize, False)
                    self.assertEqual(len(caught), 0)
                    with self.assertWarnsRegex(UserWarning, 'Skipped 1 / 2 scattered points') as caught:
                        actual = fit(second_delta, rasterize, True)
                    # stacklevel=2: the warning points at the caller.
                    self.assertEqual(os.path.abspath(caught.filename), os.path.abspath(__file__))
                    self.assertTrue(np.isfinite(actual.numpy()).all())

    def test_bspline_dense_field_with_outside_points(self):
        for dimension in (2, 3):
            origin = np.arange(dimension, dtype=float) + 10.0
            spacing = np.arange(dimension, dtype=float) + 2.0
            size = tuple(int(x) for x in np.arange(dimension) + 8)
            direction = np.eye(dimension)
            direction[:2, :2] = [[0, -1], [1, 0]]
            center = (np.array(size) - 1) / 2.0
            field = ants.from_numpy(np.zeros(size + (dimension,), dtype='float32'),
                                    origin=list(origin), spacing=list(spacing),
                                    direction=direction, has_components=True)
            def fit(indices, max_fraction=0.8):
                indices = np.atleast_2d(indices)
                return ants.fit_bspline_displacement_field(
                    displacement_field=field,
                    displacement_origins=origin + (indices * spacing) @ direction.T,
                    displacements=np.ones((len(indices), dimension)),
                    number_of_fitting_levels=1,
                    enforce_stationary_boundary=False,
                    max_fraction_outside_domain=max_fraction)
            expected = fit(center)
            for coordinate in (-100.0, -0.3):
                with self.subTest(dimension=dimension, coordinate=coordinate):
                    outside = center.copy()
                    outside[0] = coordinate
                    with self.assertWarnsRegex(
                            UserWarning, 'Skipped 1 / 2 scattered points outside the B-spline domain'):
                        actual = fit(np.stack([center, outside]))
                    nptest.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-6)
            outside = np.full(dimension, -100.0)
            with self.subTest(dimension=dimension, case='all outside, threshold'):
                with self.assertRaisesRegex(ValueError, 'Skipped 1 / 1.*More than 80%'):
                    fit(outside)
            with self.subTest(dimension=dimension, case='all outside, allowed'):
                # The dense field still constrains the fit, so this only warns.
                with self.assertWarnsRegex(UserWarning, 'Skipped 1 / 1'):
                    actual = fit(outside, max_fraction=1.0)
                nptest.assert_allclose(actual.numpy(), 0.0, atol=1e-6)

    def test_spline_fits_reject_bad_direction_shape(self):
        points = np.array([[3.0, 3.0], [5.0, 5.0]])
        domain = dict(origin=[0.0, 0.0], spacing=[1.0, 1.0], size=[8, 8])
        for direction in (np.eye(2, 3), np.eye(3, 2), np.eye(3)):
            with self.subTest(function='bspline', shape=direction.shape):
                with self.assertRaisesRegex(ValueError, 'Direction is not of shape'):
                    ants.fit_bspline_displacement_field(
                        displacement_origins=points, displacements=np.ones_like(points),
                        direction=direction, **domain)
            with self.subTest(function='thin_plate', shape=direction.shape):
                with self.assertRaisesRegex(ValueError, 'Direction is not of shape'):
                    ants.fit_thin_plate_spline_displacement_field(
                        displacement_origins=points, displacements=np.ones_like(points),
                        direction=direction, **domain)

    def test_bspline_max_fraction_outside_domain(self):
        dimension = 2
        valid = np.full((1, dimension), 3.0)
        outside = np.full((1, dimension), -100.0)
        def fit(points, rasterize, max_fraction):
            return ants.fit_bspline_displacement_field(
                displacement_origins=points,
                displacements=np.ones_like(points),
                origin=np.zeros(dimension), spacing=np.ones(dimension),
                size=np.full(dimension, 8), direction=np.eye(dimension),
                rasterize_points=rasterize, number_of_fitting_levels=1,
                enforce_stationary_boundary=False,
                max_fraction_outside_domain=max_fraction)
        for rasterize in (True, False):
            with self.subTest(rasterize=rasterize, case='at threshold'):
                with self.assertWarnsRegex(UserWarning, 'Skipped 1 / 2'):
                    fit(np.concatenate([valid, outside]), rasterize, 0.5)
            with self.subTest(rasterize=rasterize, case='above threshold'):
                with self.assertRaisesRegex(
                        ValueError, 'Skipped 2 / 3.*More than 50%.*max_fraction_outside_domain = 0.5'):
                    fit(np.concatenate([valid, outside, outside]), rasterize, 0.5)
            with self.subTest(rasterize=rasterize, case='zero tolerance'):
                with self.assertRaisesRegex(ValueError, 'Skipped 1 / 2.*More than 0%'):
                    fit(np.concatenate([valid, outside]), rasterize, 0.0)
            with self.subTest(rasterize=rasterize, case='all outside'):
                with self.assertRaisesRegex(ValueError, 'Skipped 2 / 2.*All points are outside'):
                    fit(np.concatenate([outside, outside]), rasterize, 1.0)
            for bad in (-0.1, 1.5, float('nan')):
                with self.subTest(rasterize=rasterize, bad=bad):
                    with self.assertRaisesRegex(ValueError, 'must be in'):
                        fit(valid, rasterize, bad)

    def test_rank_intensity(self):
        img = ants.image_read(ants.get_data('r16'))
        ants.rank_intensity(img)

    def test_ilr(self):
        nsub = 20
        mu, sigma = 0, 1
        outcome = np.random.normal( mu, sigma, nsub )
        covar = np.random.normal( mu, sigma, nsub )
        mat = np.random.normal( mu, sigma, (nsub, 500 ) )
        mat2 = np.random.normal( mu, sigma, (nsub, 500 ) )
        data = {'covar':covar,'outcome':outcome}
        df = pd.DataFrame( data )
        vlist = { "mat1": mat, "mat2": mat2 }
        myform = " outcome ~ covar * mat1 "
        result = ants.ilr( df, vlist, myform)
        myform = " mat2 ~ covar + mat1 "
        result = ants.ilr( df, vlist, myform)

    def test_quantile(self):
        img = ants.image_read(ants.get_data('r16'))
        ants.quantile(img, 0.5)
        ants.quantile(img, (0.5, 0.75))

    def test_quantile_mixed_scale_input_uses_percentiles(self):
        values = np.arange(1, 101, dtype=np.float32).reshape(10, 10)
        image = ants.from_numpy(values)
        for q in ((0.5, 1, 10), [0.5, 1, 10]):
            with self.subTest(q=q):
                result = ants.quantile(image, q)
                nptest.assert_allclose(result, np.percentile(values, q))

    def test_quantile_unit_interval_input_uses_quantiles(self):
        values = np.arange(1, 101, dtype=np.float32).reshape(10, 10)
        image = ants.from_numpy(values)
        for q in ((0, 0.5, 1), [0, 0.5, 1]):
            with self.subTest(q=q):
                result = ants.quantile(image, q)
                nptest.assert_allclose(result, np.quantile(values, q))

    def test_quantile_out_of_bounds(self):
        image = ants.from_numpy(np.array([[1, 2], [3, 4]], dtype=np.float32))
        for q in (-0.1, 100.1, (-0.1, 0.5), [0.5, -0.1],
                  (-1, 50), [50, -1], (50, 100.1), [100.1, 50]):
            with self.subTest(q=q):
                with self.assertRaises(ValueError):
                    ants.quantile(image, q)

    def test_quantile_percentile_boundaries(self):
        image = ants.from_numpy(np.array([[1, 2], [3, 4]], dtype=np.float32))
        for q, expected in ((0, 1), (1, 4), (100, 4),
                            ((0, 100), (1, 4)), ([0, 100], (1, 4))):
            with self.subTest(q=q):
                nptest.assert_allclose(ants.quantile(image, q), expected)

    def test_quantile_positive_and_nonzero(self):
        values = np.array([[-10, 0], [10, 20]], dtype=np.float32)
        image = ants.from_numpy(values)
        cases = (
            (True, True, (10, 15, 20)),
            (True, False, (10, 15, 20)),
            (False, True, (-10, 10, 20)),
            (False, False, (-10, 5, 20)),
        )
        for positive, nonzero, expected in cases:
            for q in (0.5, 50, (0, 0.5, 1), [0, 0.5, 1],
                      (0, 50, 100), [0, 50, 100]):
                with self.subTest(q=q, positive=positive, nonzero=nonzero):
                    result = ants.quantile(image, q, positive=positive, nonzero=nonzero)
                    expected_result = expected if isinstance(q, (list, tuple)) else expected[1]
                    nptest.assert_allclose(result, expected_result)

    def test_quantile_filter_defaults(self):
        image = ants.from_numpy(np.array([[-10, 0], [10, 20]], dtype=np.float32))
        for kwargs, expected in (({}, 15), ({"nonzero": False}, 15),
                                 ({"positive": False}, 10)):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(ants.quantile(image, 0.5, **kwargs), expected)
                self.assertEqual(image.quantile(0.5, **kwargs), expected)

    def test_bandpass(self):
        brainSignal = np.random.randn( 400, 1000 )
        tr = 1
        filtered = ants.bandpass_filter_matrix( brainSignal, tr = tr )

    def test_compcorr(self):
        cc = ants.compcor( ants.image_read(ants.get_ants_data("ch2")) )

    def test_histogram_match(self):
        src_img = ants.image_read(ants.get_data('r16'))
        ref_img = ants.image_read(ants.get_data('r64'))
        src_ref = ants.histogram_match_image(src_img, ref_img)

        src_img = ants.image_read(ants.get_data('r16'))
        ref_img = ants.image_read(ants.get_data('r64'))
        src_ref = ants.histogram_match_image2(src_img, ref_img)

        # vary match points
        expected = ants.histogram_match_image2(src_img, ref_img, match_points=10)
        points = np.linspace(0, 1, 10)
        for match_points in [np.int64(10), points, tuple(points), list(points)]:
            actual = ants.histogram_match_image2(src_img, ref_img, match_points=match_points)
            assert_same_image(actual, expected)



    def test_histogram_match_image2_includes_maximum(self):
        for shape in ((8, 8), (4, 4, 4)):
            for masked in (False, True):
                with self.subTest(shape=shape, masked=masked):
                    values = np.arange(64, dtype=np.float32).reshape(shape)
                    # Multiple voxels share the maximum and must all be mapped.
                    values.flat[-2] = values.flat[-1]
                    selected = np.ones(shape, dtype=bool)
                    mask = None
                    if masked:
                        # Values outside the fitted range remain unchanged.
                        values.flat[0], values.flat[1] = -100, 1000
                        selected.flat[:2] = False
                        mask = ants.from_numpy(selected.astype(np.uint8))
                    source = ants.from_numpy(values)
                    result = ants.histogram_match_image2(
                        source, source + 100, source_mask=mask, reference_mask=mask)
                    expected = values.copy()
                    expected[selected] += 100
                    # B-spline fitting approximates the constant intensity shift.
                    nptest.assert_allclose(result.numpy(), expected, atol=1e-2, rtol=0)
                    nptest.assert_array_equal(result.numpy()[~selected], values[~selected])

    def test_averaging(self):
        x0=[ ants.get_data('r16'), ants.get_data('r27'), ants.get_data('r62'), ants.get_data('r64') ]
        x1=[]
        for k in range(len(x0)):
            x1.append( ants.image_read( x0[k] ) )
        avg=ants.average_images(x0)
        avg1=ants.average_images(x1)
        avg2=ants.average_images(x1,mask=0)
        avg3=ants.average_images(x1,mask=1,normalize=True)

    def test_n3_2(self):
        image = ants.image_read( ants.get_ants_data('r16') )
        image_n3 = ants.n3_bias_field_correction2(image)

    def test_add_noise(self):
        image = ants.image_read(ants.get_ants_data('r16'))
        noise_image = ants.add_noise_to_image(image, 'additivegaussian', (0.0, 1.0))
        noise_image = ants.add_noise_to_image(image, 'saltandpepper', (0.1, 0.0, 100.0))
        noise_image = ants.add_noise_to_image(image, 'shot', 1.0)
        noise_image = ants.add_noise_to_image(image, 'speckle', 1.0)

    def test_hessian_objectness(self):
        image = ants.image_read(ants.get_ants_data('r16'))
        hessian = ants.hessian_objectness(image)

    def test_thin_plate_spline(self):
        points = np.array([[-50, -50]])
        deltas = np.array([[10, 10]])
        tps_field = ants.fit_thin_plate_spline_displacement_field(
        displacement_origins=points, displacements=deltas,
        origin=[0.0, 0.0], spacing=[1.0, 1.0], size=[100, 100],
        direction=np.array([[-1, 0], [0, -1]]))

    def test_multi_label_morph(self):
        img = ants.image_read(ants.get_data('r16'))
        labels = ants.get_mask(img,1,150) + ants.get_mask(img,151,225) * 2
        labels_dilated = ants.multi_label_morphology(labels, 'MD', 2)
        # should see original label regions preserved in dilated version
        # label N should have mean N and 0 variance
        print(ants.label_stats(labels_dilated, labels))

    def test_hausdorff_distance(self):
        r16 = ants.image_read( ants.get_ants_data('r16') )
        r64 = ants.image_read( ants.get_ants_data('r64') )
        s16 = ants.kmeans_segmentation( r16, 3 )['segmentation']
        s64 = ants.kmeans_segmentation( r64, 3 )['segmentation']
        stats = ants.hausdorff_distance(s16, s64)

    def test_channel_order(self):
        data = np.arange(30, dtype=np.float32).reshape(5, 6)
        images = [ants.from_numpy(data), ants.from_numpy(data + 100)]
        merged = ants.merge_channels(images)
        nptest.assert_array_equal(merged.numpy(), np.stack([data, data + 100], axis=-1))
        nptest.assert_array_equal(merged.view(), np.stack([data, data + 100], axis=-1))
        for actual, expected in zip(ants.split_channels(merged), images):
            nptest.assert_array_equal(actual.numpy(), expected.numpy())

    def test_polar_decomposition(self):
        # Helper functions for creating known matrices
        def make_known_rotation(theta_deg):
            theta = np.deg2rad(theta_deg)
            R = np.eye(3)
            R[:2, :2] = [[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta),  np.cos(theta)]]
            return R
        def make_known_scaling_matrix(sx, sy, sz):
            return np.diag([sx, sy, sz])

        # 1. Setup: Create a matrix from a known P and Z.
        # The key is to multiply them in the order P @ Z.
        P_known = make_known_scaling_matrix(2.5, 1.0, 1.5)
        Z_known = make_known_rotation(42) # Use Z for "orthogonal" part
        # Construct X using the left decomposition structure: X = P @ Z
        X = P_known @ Z_known

        # 2. Decompose the matrix using the function
        result = ants.polar_decomposition(X)
        P_est = result["P"]
        Z_est = result["Z"]
        X_reconstructed = result["Xtilde"]

        # 3. Assertions
        # a. Check if the reconstruction is close to the original matrix.
        nptest.assert_almost_equal(X, X_reconstructed)
        # b. Check if the estimated symmetric part is close to the known one.
        nptest.assert_almost_equal(P_known, P_est)
        # c. Check if the estimated orthogonal part is close to the known one.
        nptest.assert_almost_equal(Z_known, Z_est)

    def test_convergence_monitoring(self):
        f = [1 / i for i in range(1, 100)]
        convergence = ants.convergence_monitoring(f, window_size=10)
        nptest.assert_almost_equal(convergence, 0.0, decimal=3)

@unittest.skipIf(sitk is None, "SimpleITK is not installed")
class TestModule_sitk_to_ants(unittest.TestCase):
    def setUp(self):
        shape = (32, 24, 16)
        self.img = sitk.GetImageFromArray(np.arange(np.prod(shape), dtype=float).reshape(shape))
        self.img.SetSpacing([0.5, 0.5, 2.0])
        self.img.SetOrigin([1.2, 5.7, -3.4])
        self.img.SetDirection(sitk.VersorTransform([1, 0, 0], 0.5).GetMatrix())

    def tearDown(self):
        pass

    # Basic tests with 3D image
    def test_from_sitk(self):
        ants_img = ants.from_sitk(self.img)

        with TemporaryDirectory() as temp_dir:
            temp_fpath = os.path.join(temp_dir, "img.nrrd")
            ants.image_write(ants_img, temp_fpath)
            img = sitk.ReadImage(temp_fpath)

        nptest.assert_equal(
            sitk.GetArrayViewFromImage(self.img), sitk.GetArrayViewFromImage(img)
        )
        nptest.assert_almost_equal(self.img.GetOrigin(), img.GetOrigin())
        nptest.assert_almost_equal(self.img.GetSpacing(), img.GetSpacing())
        nptest.assert_almost_equal(self.img.GetDirection(), img.GetDirection())


    def test_to_sitk(self):
        with TemporaryDirectory() as temp_dir:
            temp_fpath = os.path.join(temp_dir, "img.nrrd")
            sitk.WriteImage(self.img, temp_fpath)
            ants_img = ants.image_read(temp_fpath)

        img = ants.to_sitk(ants_img)

        nptest.assert_equal(
            sitk.GetArrayViewFromImage(self.img), sitk.GetArrayViewFromImage(img)
        )
        nptest.assert_almost_equal(self.img.GetOrigin(), img.GetOrigin())
        nptest.assert_almost_equal(self.img.GetSpacing(), img.GetSpacing())
        nptest.assert_almost_equal(self.img.GetDirection(), img.GetDirection())


    def test_roundtrip_scalar_vector(self):
        """
        Tests roundtrip conversions between ANTsPy and SimpleITK
        for scalar and vector images in 2D, 3D, and 4D.
        """
        # Load 2D scalar image
        base_2d = ants.image_read(ants.get_ants_data('r16'))
        base_2d = ants.resample_image(base_2d, (48, 64), use_voxels=True, interp_type=1)

        # Set interesting spacing, origin, direction for 2D
        base_2d.set_spacing((1.5, 2.0))
        base_2d.set_origin((1.2, 3.4))
        theta = math.radians(16)
        base_2d.set_direction([
           [math.cos(theta), -math.sin(theta)],
           [math.sin(theta),  math.cos(theta)]
        ])

        base_arr_2d = base_2d.numpy()

        test_cases = []

        # 2D scalar
        img_2d_scalar = ants.from_numpy(
            base_arr_2d,
            has_components=False,
            spacing=base_2d.spacing,
            origin=base_2d.origin,
            direction=base_2d.direction,
        )
        test_cases.append(("2D scalar", img_2d_scalar))

        # 2D vector
        arr_vec = np.stack([base_arr_2d, base_arr_2d], axis=-1)
        img_2d_vector = ants.from_numpy(
            arr_vec,
            has_components=True,
            spacing=base_2d.spacing,
            origin=base_2d.origin,
            direction=base_2d.direction,
        )
        test_cases.append(("2D vector", img_2d_vector))

        # --- 3D setup ---

        # Make 3D volume by stacking slices
        arr_3d = np.stack([base_arr_2d]*5, axis=-1)

        # 3D spacing and origin
        spacing_3d = base_2d.spacing + (2.5,)  # (1.5, 2.0, 2.5)
        origin_3d = base_2d.origin + (5.6,)    # (1.2, 3.4, 5.6)

        # 3D direction: rotation about Z axis
        theta = math.radians(30)  # 30 degrees
        direction_3d = np.array([
            [math.cos(theta), -math.sin(theta), 0],
            [math.sin(theta),  math.cos(theta), 0],
            [0,                 0,                1]
        ])

        # 3D scalar
        img_3d_scalar = ants.from_numpy(
            arr_3d,
            has_components=False,
            spacing=spacing_3d,
            origin=origin_3d,
            direction=direction_3d,
        )
        test_cases.append(("3D scalar", img_3d_scalar))

        # 3D vector
        arr_vec_3d = np.stack([arr_3d, arr_3d], axis=-1)
        img_3d_vector = ants.from_numpy(
            arr_vec_3d,
            has_components=True,
            spacing=spacing_3d,
            origin=origin_3d,
            direction=direction_3d,
        )
        test_cases.append(("3D vector", img_3d_vector))

        # --- 4D setup ---

        # Make 4D volume by stacking 3D volumes
        arr_4d = np.stack([arr_3d]*4, axis=-1)

        # 4D spacing and origin
        spacing_4d = spacing_3d + (0.8,)
        origin_4d = origin_3d + (0.0,)

        # 4D direction matrix is same as 3D in space
        direction_4d = np.eye(4)
        direction_4d[:3, :3] = direction_3d


        # 4D scalar
        img_4d_scalar = ants.from_numpy(
            arr_4d,
            has_components=False,
            spacing=spacing_4d,
            origin=origin_4d,
            direction=direction_4d,
        )
        test_cases.append(("4D scalar", img_4d_scalar))

        # 4D vector
        arr_vec_4d = np.stack([arr_4d, arr_4d], axis=-1)
        img_4d_vector = ants.from_numpy(
            arr_vec_4d,
            has_components=True,
            spacing=spacing_4d,
            origin=origin_4d,
            direction=direction_4d,
        )
        test_cases.append(("4D vector", img_4d_vector))

        # Now test round-trip for each
        for name, ants_img in test_cases:
            print(f"Testing {name}")

            # Convert to SimpleITK and back
            sitk_img = ants.to_sitk(ants_img)
            ants_img2 = ants.from_sitk(sitk_img)

            # Basic checks
            assert ants_img.dimension == ants_img2.dimension, f"Dimension mismatch for {name}"
            assert ants_img.shape == ants_img2.shape, f"Shape mismatch for {name}"
            assert ants_img.components == ants_img2.components, f"Components mismatch for {name}"

            # Pixel value checks (floating point tolerant)
            arr1 = ants_img.numpy()
            arr2 = ants_img2.numpy()
            np.testing.assert_allclose(
                arr1, arr2, rtol=1e-5, atol=1e-8,
                err_msg=f"Pixel data mismatch for {name}"
            )


class TestNiftiTransformFallback(unittest.TestCase):

    def setUp(self):
        self.metadata = {
            'srow_x': '1 0 0 10',
            'srow_y': '0 1 0 20',
            'srow_z': '0 0 1 30',
            'sform_code': '1',
            'qform_code': '0',
            'pixdim[1]': '1',
            'pixdim[2]': '1',
            'pixdim[3]': '1',
            'qto_xyz': np.eye(4).tolist(),
        }

    def test_sform_used_when_qform_code_is_zero(self):
        # An uncoded qform must allow the valid sform, regardless of preference.
        for prefer_sform in (False, True):
            for have_qto in (False, True):
                with self.subTest(prefer_sform=prefer_sform, have_qto=have_qto):
                    metadata = dict(self.metadata)
                    if not have_qto:
                        del metadata['qto_xyz']
                    result = ants.get_nifti_spatial_transform_from_metadata(
                        metadata, prefer_sform=prefer_sform)
                    self.assertEqual(result['transform_source'], 'sform')
                    nptest.assert_allclose(result['origin'], [-10, -20, 30])
                    nptest.assert_allclose(result['spacing'], [1, 1, 1])
                    nptest.assert_allclose(result['direction'], np.diag([-1, -1, 1]))

    def test_coded_qform_preserves_preference(self):
        # Distinct origins reveal which transform wins when both are coded.
        self.metadata['qform_code'] = '1'
        for prefer_sform in (False, True):
            with self.subTest(prefer_sform=prefer_sform):
                result = ants.get_nifti_spatial_transform_from_metadata(
                    self.metadata, prefer_sform=prefer_sform)
                self.assertEqual(result['transform_source'], 'sform' if prefer_sform else 'qform')
                nptest.assert_allclose(result['origin'], [-10, -20, 30] if prefer_sform else [0, 0, 0])

    def test_other_missing_qforms_do_not_gain_fallback(self):
        # Missing or nonzero qform codes retain their existing fallback behavior.
        for qform_code in (None, '-1', '1'):
            for have_qto in (False, True):
                if qform_code == '1' and have_qto:
                    continue
                with self.subTest(qform_code=qform_code, have_qto=have_qto):
                    metadata = dict(self.metadata, qform_code=qform_code)
                    if qform_code is None:
                        del metadata['qform_code']
                    if not have_qto:
                        del metadata['qto_xyz']
                    with self.assertWarnsRegex(RuntimeWarning, 'No usable sform or qform'):
                        self.assertIsNone(ants.get_nifti_spatial_transform_from_metadata(
                            metadata, prefer_sform=False))

    def test_uncoded_sform_is_not_used(self):
        # A zero qform code must not admit an sform whose code is nonpositive.
        for sform_code in ('0', '-1'):
            with self.subTest(sform_code=sform_code):
                metadata = dict(self.metadata, sform_code=sform_code)
                with self.assertWarnsRegex(RuntimeWarning, 'No sform or qform present'):
                    self.assertIsNone(ants.get_nifti_spatial_transform_from_metadata(
                        metadata, prefer_sform=False))

    def test_fallback_requires_usable_sform(self):
        # A newly considered sform must still pass the existing spacing checks.
        self.metadata['srow_x'] = '2 0 0 10'
        with self.assertWarnsRegex(RuntimeWarning, 'does not match NIfTI pixdim'):
            self.assertIsNone(ants.get_nifti_spatial_transform_from_metadata(
                self.metadata, prefer_sform=False))


class TestModule_nifti_utils(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load once for all tests
        cls.mni_src = ants.image_read(ants.get_ants_data("mni"))
        cls.mni_src_metadata = ants.read_image_metadata(ants.get_ants_data("mni"))


    def setUp(self):
        self.mni = ants.image_clone(self.mni_src)
        self.mni_metadata = dict(self.mni_src_metadata)


    def tearDown(self):
        pass


    def test_nifti_utils_examples(self):
        pass


    def test_qform_info(self):
        pixdim_spacing = [float(p) for p in [self.mni_metadata['pixdim[1]'],
                                            self.mni_metadata['pixdim[2]'],
                                            self.mni_metadata['pixdim[3]']]]

        qform_spatial_info = ants.get_nifti_qform_spatial_info(self.mni_metadata)

        # Check direction, spacing, origin
        self.assertTrue(np.allclose(
            qform_spatial_info['direction'],
            self.mni.direction,
            atol=1e-5
        ))
        self.assertTrue(np.allclose(
            qform_spatial_info['transform_spacing'],
            self.mni.spacing,
            atol=1e-5
        ))
        self.assertTrue(np.allclose(
            qform_spatial_info['pixdim_spacing'],
            pixdim_spacing,
            atol=1e-5
        ))
        self.assertTrue(np.allclose(
            qform_spatial_info['origin'],
            self.mni.origin,
            atol=1e-5
        ))


    def test_sform_info(self):

        pixdim_spacing = [float(p) for p in [self.mni_metadata['pixdim[1]'],
                                            self.mni_metadata['pixdim[2]'],
                                            self.mni_metadata['pixdim[3]']]]

        sform_spatial_info = ants.get_nifti_sform_spatial_info(self.mni_metadata)
        # Check direction, spacing, origin
        self.assertTrue(np.allclose(
            sform_spatial_info['direction'],
            self.mni.direction,
            atol=1e-5
        ))
        self.assertTrue(np.allclose(
            sform_spatial_info['transform_spacing'],
            self.mni.spacing,
            atol=1e-5
        ))
        self.assertTrue(np.allclose(
            sform_spatial_info['pixdim_spacing'],
            pixdim_spacing,
            atol=1e-5
        ))
        self.assertTrue(np.allclose(
            sform_spatial_info['origin'],
            self.mni.origin,
            atol=1e-5
        ))
        self.assertFalse(sform_spatial_info['desheared'])
        self.assertTrue(np.allclose(
            sform_spatial_info['original_shear'],
            [0.0, 0.0, 0.0],
            atol=1e-5
        ))

        # Now add a tiny shear, below threshold
        srow_x = self.mni_metadata['srow_x'].split()
        srow_x[1] = str('1e-7')
        self.mni_metadata['srow_x'] = ' '.join(srow_x)

        sform_spatial_info_nocorrect = ants.get_nifti_sform_spatial_info(self.mni_metadata)
        # Check direction, spacing, origin
        self.assertTrue(np.allclose(
            sform_spatial_info_nocorrect['direction'],
            self.mni.direction,
            atol=1e-5
        ))
        self.assertFalse(sform_spatial_info['desheared'])

        sform_spatial_info_correct = ants.get_nifti_sform_spatial_info(self.mni_metadata, deshear_threshold=0)
        # Should be identical to original
        self.assertTrue(np.allclose(
            sform_spatial_info_correct['direction'],
            self.mni.direction,
            atol=1e-12
        ))
        self.assertTrue(sform_spatial_info_correct['desheared'])


    def test_get_nifti_sform_shear(self):
        # No shear
        shear = ants.get_nifti_sform_shear(self.mni_metadata)
        self.assertTrue(np.allclose(shear, [0.0, 0.0, 0.0], atol=1e-8))

        # Add shear
        srow_x = self.mni_metadata['srow_x'].split()
        srow_x[2] = str('0.0001')
        self.mni_metadata['srow_x'] = ' '.join(srow_x)

        shear = ants.get_nifti_sform_shear(self.mni_metadata)
        self.assertTrue(np.allclose(shear, [0.0, -0.0001, 0.0], atol=1e-5))


    def test_get_nifti_spatial_transform_from_metadata(self):
        # Should be identical to mni
        xform = ants.get_nifti_spatial_transform_from_metadata(self.mni_metadata)
        self.assertTrue(np.allclose(xform['direction'], self.mni.direction, atol=1e-5))
        self.assertTrue(np.allclose(xform['spacing'], self.mni.spacing, atol=1e-5))
        self.assertTrue(np.allclose(xform['origin'], self.mni.origin, atol=1e-5))
        self.assertTrue(xform['transform_source'] == 'sform')

        # Flip sform just to be different
        mni_metadata_flip = deepcopy(self.mni_metadata)
        srow_x = self.mni_metadata['srow_x'].split()
        srow_x = [str(-float(v)) for v in srow_x]
        mni_metadata_flip['srow_x'] = ' '.join(srow_x)

        xform = ants.get_nifti_spatial_transform_from_metadata(mni_metadata_flip)
        self.assertTrue(np.allclose(xform['direction'][0], -self.mni.direction[0], atol=1e-5))
        self.assertTrue(np.allclose(xform['origin'][0], -self.mni.origin[0], atol=1e-5))

        # Prefer qform should give original
        xform_q = ants.get_nifti_spatial_transform_from_metadata(mni_metadata_flip, prefer_sform=False)
        self.assertTrue(np.allclose(xform_q['direction'], self.mni.direction, atol=1e-5))

        # Check that shear gets removed
        mni_metadata_shear = deepcopy(self.mni_metadata)
        srow_x = self.mni_metadata['srow_x'].split()
        srow_x[1] = str('-0.0001')
        mni_metadata_shear['srow_x'] = ' '.join(srow_x)
        info = ants.get_nifti_sform_spatial_info(mni_metadata_shear, deshear_threshold=0)
        self.assertTrue(np.allclose(info['original_shear'], [0.0001, 0.0, 0.0], atol=1e-6))

        xform = ants.get_nifti_spatial_transform_from_metadata(mni_metadata_shear, deshear_threshold=0, max_angle_deviation=1)
        self.assertTrue(np.allclose(xform['direction'], self.mni.direction, atol=1e-5))
        self.assertTrue(np.allclose(xform['origin'], self.mni.origin, atol=1e-5))
        self.assertTrue(np.allclose(xform['spacing'], self.mni.spacing, atol=1e-5))
        self.assertTrue(xform['transform_source'] == 'sform')

        xform = ants.get_nifti_spatial_transform_from_metadata(mni_metadata_shear, deshear_threshold=0, max_angle_deviation=1e-5)
        self.assertTrue(np.allclose(xform['direction'], self.mni.direction, atol=1e-5))
        self.assertTrue(np.allclose(xform['origin'], self.mni.origin, atol=1e-5))
        self.assertTrue(np.allclose(xform['spacing'], self.mni.spacing, atol=1e-5))
        self.assertTrue(xform['transform_source'] == 'qform')


    def test_get_nifti_spatial_transform_from_metadata_verbose(self):
        # verbose should only print, not change which transform is used
        mni_metadata_flip = deepcopy(self.mni_metadata)
        srow_x = self.mni_metadata['srow_x'].split()
        srow_x = [str(-float(v)) for v in srow_x]
        mni_metadata_flip['srow_x'] = ' '.join(srow_x)

        xform = ants.get_nifti_spatial_transform_from_metadata(mni_metadata_flip, verbose=True)
        self.assertTrue(xform['transform_source'] == 'sform')
        self.assertTrue(np.allclose(xform['origin'][0], -self.mni.origin[0], atol=1e-5))

        # sform only
        mni_metadata_flip['qform_code'] = '0'
        xform = ants.get_nifti_spatial_transform_from_metadata(mni_metadata_flip, verbose=True)
        self.assertTrue(xform['transform_source'] == 'sform')
        self.assertTrue(np.allclose(xform['origin'][0], -self.mni.origin[0], atol=1e-5))


    def test_set_nifti_spatial_transform_from_metadata(self):
        # Flip sform
        mni_metadata_flip = deepcopy(self.mni_metadata)
        srow_x = self.mni_metadata['srow_x'].split()
        srow_x = [str(-float(v)) for v in srow_x]
        mni_metadata_flip['srow_x'] = ' '.join(srow_x)

        mni_copy = ants.image_clone(self.mni)
        ants.set_nifti_spatial_transform_from_metadata(mni_copy, mni_metadata_flip)
        self.assertTrue(np.allclose(mni_copy.direction[0], -self.mni.direction[0], atol=1e-5))
        self.assertTrue(np.allclose(mni_copy.direction[1], self.mni.direction[1], atol=1e-5))
        self.assertTrue(np.allclose(mni_copy.direction[2], self.mni.direction[2], atol=1e-5))
        self.assertTrue(np.allclose(mni_copy.origin[0], -self.mni.origin[0], atol=1e-5))
        self.assertTrue(np.allclose(mni_copy.origin[1], self.mni.origin[1], atol=1e-5))
        self.assertTrue(np.allclose(mni_copy.origin[2], self.mni.origin[2], atol=1e-5))

        # Make a time series image
        mni_metadata_ts = deepcopy(mni_metadata_flip)
        mni_metadata_ts['dim[0]'] = '4'
        mni_metadata_ts['dim[4]'] = '3'
        mni_metadata_ts['pixdim[4]'] = '2.0'
        array_list = [img.numpy() for img in [self.mni, self.mni, self.mni]]
        stacked_array = np.stack(array_list, axis=-1)
        mni_ts = ants.from_numpy(
            stacked_array,
            has_components=False,
            spacing=self.mni.spacing + (2.0,),
            origin=self.mni.origin + (0.0,),
            direction=np.eye(4)
        )
        ants.set_nifti_spatial_transform_from_metadata(mni_ts, mni_metadata_ts)

        mni_ts_expected_direction = np.eye(4)
        mni_ts_expected_direction[:3,:3] = mni_copy.direction

        self.assertTrue(np.allclose(mni_ts.direction, mni_ts_expected_direction, atol=1e-5))
        self.assertTrue(np.allclose(mni_ts.origin, mni_copy.origin + (0.0,), atol=1e-5))
        self.assertTrue(np.allclose(mni_ts.spacing, mni_copy.spacing + (2.0,), atol=1e-5))


@unittest.skipIf(nib is None, "nibabel is not installed")
class TestModule_nibabel_to_ants(unittest.TestCase):
    def setUp(self):
        # Voxel spacing
        self.spacing = np.array((0.5, 1.25, 2.0))

        # Rotation: oblique axes
        rx, ry, rz = np.deg2rad([5.0, -10.0, 15.0])

        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(rx), -np.sin(rx)],
            [0, np.sin(rx),  np.cos(rx)]
        ])

        Ry = np.array([
            [ np.cos(ry), 0, np.sin(ry)],
            [ 0,          1, 0         ],
            [-np.sin(ry), 0, np.cos(ry)]
        ])

        Rz = np.array([
            [np.cos(rz), -np.sin(rz), 0],
            [np.sin(rz),  np.cos(rz), 0],
            [0,           0,          1]
        ])

        self.direction = Rz @ Ry @ Rx  # intrinsic rotations

        # Direction × spacing
        M = self.direction @ np.diag(self.spacing)

        # Translation
        origin = np.array((1.2, 5.7, -3.4))
        # Full affine
        self.affine_mat = np.eye(4)
        self.affine_mat[:3, :3] = M
        self.affine_mat[:3, 3] = origin

        # Image
        self.shape = (32, 24, 16)
        data = np.arange(np.prod(self.shape), dtype=float).reshape(self.shape)

        self.img = nib.nifti1.Nifti1Image(data, affine=self.affine_mat)
        self.img.header['descrip'] = 'nib_ants_test'
        self.img.header.set_xyzt_units('mm', 'sec') # required to set pixdims correctly

        # ANTs spatial info in LPS+ coordinates
        self.ants_affine = ants.nifti_utils._ras_to_lps_affine(self.affine_mat)
        _, self.ants_direction = ants.nifti_utils._spacing_and_dirs_from_affine(self.ants_affine[:3, :3])

    def tearDown(self):
        pass

    # Basic tests with 3D image
    def test_from_nibabel(self):
        ants_img = ants.from_nibabel_nifti(self.img)

        self.assertTrue(np.allclose(ants_img.spacing, self.img.header.get_zooms(), atol=1e-5))
        self.assertAlmostEqual(ants_img.origin[0], -1.0 * self.affine_mat[0, 3], places=5)
        self.assertAlmostEqual(ants_img.origin[1], -1.0 * self.affine_mat[1, 3], places=5)
        self.assertAlmostEqual(ants_img.origin[2],  self.affine_mat[2, 3], places=5)

        self.assertTrue(np.allclose(ants_img.direction, self.ants_direction, atol=1e-5))

        with TemporaryDirectory() as temp_dir:
            temp_fpath = os.path.join(temp_dir, "img.nii.gz")
            ants.image_write(ants_img, temp_fpath)
            img = nib.load(temp_fpath)

            self.assertTrue(np.allclose(self.img.get_fdata(),img.get_fdata(), atol=1e-5))
            self.assertTrue(np.allclose(self.img.affine, img.affine, atol=1e-5))


    def test_to_nibabel(self):
        with TemporaryDirectory() as temp_dir:
            temp_fpath = os.path.join(temp_dir, "img_nib.nii.gz")
            nib.save(self.img, temp_fpath)
            ants_img = ants.image_read(temp_fpath)
            nib_img = nib.load(temp_fpath)

            img = ants.to_nibabel_nifti(ants_img)

            self.assertTrue(np.allclose(self.img.get_fdata(), img.get_fdata(), atol=1e-5))
            self.assertTrue(np.allclose(self.img.affine, img.affine, atol=1e-5))

            # Test roundtrip
            ants_img2 = ants.from_nibabel_nifti(nib_img)
            nib_img2 = ants.to_nibabel_nifti(ants_img2, header=self.img.header)

            self.assertTrue(np.allclose(self.img.get_fdata(), nib_img2.get_fdata(), atol=1e-5))
            self.assertTrue(np.allclose(self.img.affine, nib_img2.affine, atol=1e-5))
            self.assertEqual(self.img.header['descrip'], nib_img2.header['descrip'])


    def test_timeseries(self):
        with TemporaryDirectory() as temp_dir:
            temp_fpath = os.path.join(temp_dir, "img_nib_ts.nii.gz")
            # Make a time series by stacking 3 copies
            data = np.stack([self.img.get_fdata()]*3, axis=-1)
            affine = self.img.affine
            nib_img_ts = nib.nifti1.Nifti1Image(data, affine)
            self.assertEqual(nib_img_ts.ndim, 4)
            nib_img_ts.header.set_xyzt_units('mm', 'sec') # required to set pixdims correctly
            time_origin = 2.0
            nib_img_ts.header['toffset'] = time_origin
            nib.save(nib_img_ts, temp_fpath)

            ants_img = ants.image_read(temp_fpath)
            self.assertEqual(ants_img.dimension, 4)
            self.assertEqual(ants_img.shape, data.shape)
            self.assertAlmostEqual(ants_img.origin[-1], time_origin, places=5)

            nib_img2 = ants.to_nibabel_nifti(ants_img)

            self.assertEqual(nib_img2.ndim, 4)
            self.assertTrue(np.allclose(nib_img_ts.get_fdata(), nib_img2.get_fdata(), atol=1e-5))
            self.assertTrue(np.allclose(nib_img_ts.affine, nib_img2.affine, atol=1e-5))
            self.assertTrue(np.allclose(nib_img2.header['toffset'], time_origin, atol=1e-5))

            ants_img2 = ants.from_nibabel_nifti(nib_img2)
            self.assertEqual(ants_img2.dimension, 4)
            self.assertEqual(ants_img2.shape, data.shape)
            self.assertTrue(np.allclose(ants_img.origin, ants_img2.origin, atol=1e-5))
            self.assertTrue(np.allclose(ants_img.spacing, ants_img2.spacing, atol=1e-5))
            self.assertTrue(np.allclose(ants_img.direction, ants_img2.direction, atol=1e-5))


    def test_multicomponent(self):
        # Make a multi-component image by stacking two copies
        data = np.stack([self.img.get_fdata(), self.img.get_fdata()], axis=-1)
        data = np.expand_dims(data, axis=3)  # make 5D
        affine = self.img.affine
        nib_img_vec = nib.nifti1.Nifti1Image(data, affine)
        nib_img_vec.header['descrip'] = 'nib_ants_test_vector'
        nib_img_vec.header.set_xyzt_units('mm', 'sec') # required to set pixdims correctly

        self.assertEqual(nib_img_vec.ndim, 5)
        self.assertEqual(nib_img_vec.shape[-1], 2)  # components

        ants_img = ants.from_nibabel_nifti(nib_img_vec)

        self.assertEqual(ants_img.dimension, 3)
        self.assertEqual(ants_img.components, 2)
        self.assertTrue(np.allclose(ants_img.spacing, self.img.header.get_zooms(), atol=1e-5))
        self.assertAlmostEqual(ants_img.origin[0], -1.0 * self.affine_mat[0, 3], places=5)
        self.assertAlmostEqual(ants_img.origin[1], -1.0 * self.affine_mat[1, 3], places=5)
        self.assertAlmostEqual(ants_img.origin[2],  self.affine_mat[2, 3], places=5)

        self.assertTrue(np.allclose(ants_img.direction, self.ants_direction, atol=1e-5))

        ants_img_back = ants.to_nibabel_nifti(ants_img)

        self.assertEqual(ants_img_back.shape[-1], 2)
        self.assertTrue(np.allclose(nib_img_vec.get_fdata(), ants_img_back.get_fdata(), atol=1e-5))
        self.assertTrue(np.allclose(nib_img_vec.affine, ants_img_back.affine, atol=1e-5))




@unittest.skipIf(nib is None, "nibabel is not installed")
class TestModule_convert_nibabel(unittest.TestCase):
    """Tests for the short `ants.to_nibabel` / `ants.from_nibabel` names (#693).

    Same oblique-geometry fixture as TestModule_nibabel_to_ants, exercised
    through the short names. The sform/qform tests pin down the affine
    convention: nibabel's `.affine` is the sform when `sform_code > 0`,
    otherwise the qform, and ANTsPy (ITK, LPS+) flips the sign of the
    first two world axes relative to nibabel (NIfTI, RAS+).
    """

    def setUp(self):
        # Voxel spacing
        self.spacing = np.array((0.5, 1.25, 2.0))

        # Rotation: oblique axes
        rx, ry, rz = np.deg2rad([5.0, -10.0, 15.0])

        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(rx), -np.sin(rx)],
            [0, np.sin(rx),  np.cos(rx)]
        ])

        Ry = np.array([
            [ np.cos(ry), 0, np.sin(ry)],
            [ 0,          1, 0         ],
            [-np.sin(ry), 0, np.cos(ry)]
        ])

        Rz = np.array([
            [np.cos(rz), -np.sin(rz), 0],
            [np.sin(rz),  np.cos(rz), 0],
            [0,           0,          1]
        ])

        self.direction = Rz @ Ry @ Rx  # intrinsic rotations

        # Direction x spacing
        M = self.direction @ np.diag(self.spacing)

        # Translation
        origin = np.array((1.2, 5.7, -3.4))
        # Full affine
        self.affine_mat = np.eye(4)
        self.affine_mat[:3, :3] = M
        self.affine_mat[:3, 3] = origin

        # A second, different rigid affine with the SAME zooms (so the
        # header pixdim check in from_nibabel still passes) to use as
        # the qform in the sform-vs-qform tests.
        rx2, ry2, rz2 = np.deg2rad([-3.0, 8.0, -25.0])
        Rx2 = np.array([
            [1, 0, 0],
            [0, np.cos(rx2), -np.sin(rx2)],
            [0, np.sin(rx2),  np.cos(rx2)]
        ])
        Ry2 = np.array([
            [ np.cos(ry2), 0, np.sin(ry2)],
            [ 0,          1, 0           ],
            [-np.sin(ry2), 0, np.cos(ry2)]
        ])
        Rz2 = np.array([
            [np.cos(rz2), -np.sin(rz2), 0],
            [np.sin(rz2),  np.cos(rz2), 0],
            [0,           0,           1]
        ])
        self.qform_affine = np.eye(4)
        self.qform_affine[:3, :3] = (Rz2 @ Ry2 @ Rx2) @ np.diag(self.spacing)
        self.qform_affine[:3, 3] = np.array((-7.0, 3.0, 11.0))

        # Image
        self.shape = (32, 24, 16)
        data = np.arange(np.prod(self.shape), dtype=float).reshape(self.shape)

        self.img = nib.nifti1.Nifti1Image(data, affine=self.affine_mat)
        self.img.header['descrip'] = 'nib_ants_test'
        self.img.header.set_xyzt_units('mm', 'sec')  # required to set pixdims correctly

        # ANTs spatial info in LPS+ coordinates
        self.ants_affine = ants.nifti_utils._ras_to_lps_affine(self.affine_mat)
        _, self.ants_direction = ants.nifti_utils._spacing_and_dirs_from_affine(self.ants_affine[:3, :3])

    def tearDown(self):
        pass

    def test_short_names_exist(self):
        # The names requested in #693, missing from the 0.5.3 API
        self.assertTrue(callable(ants.to_nibabel))
        self.assertTrue(callable(ants.from_nibabel))
        self.assertEqual(ants.to_nibabel.__module__, "ants.utils.convert_nibabel")
        self.assertEqual(ants.from_nibabel.__module__, "ants.utils.convert_nibabel")

    def test_roundtrip_3d(self):
        ants_img = ants.from_nibabel(self.img)
        nib_img = ants.to_nibabel(ants_img)

        self.assertTrue(np.allclose(self.img.get_fdata(), nib_img.get_fdata(), atol=1e-5))
        self.assertTrue(np.allclose(self.img.affine, nib_img.affine, atol=1e-5))

        # And back again: geometry must be stable across round-trips
        ants_img2 = ants.from_nibabel(nib_img)
        self.assertTrue(np.allclose(ants_img.spacing, ants_img2.spacing, atol=1e-5))
        self.assertTrue(np.allclose(ants_img.origin, ants_img2.origin, atol=1e-5))
        self.assertTrue(np.allclose(ants_img.direction, ants_img2.direction, atol=1e-5))

    def test_from_nibabel_pixeltype_names(self):
        # Documented pixeltype values are the ITK names accepted by
        # from_nibabel_nifti, not NumPy dtype names (Copilot review on #962).
        # "double" keeps float64: the pixeltype is passed through to
        # ants.from_numpy (maintainer review on #962, cookpa).
        itk_to_np = {
            "unsigned char": np.uint8,
            "unsigned int": np.uint32,
            "float": np.float32,
            "double": np.float64,
        }
        for pixeltype in ("unsigned char", "unsigned int", "float", "double"):
            ants_img = ants.from_nibabel(self.img, pixeltype=pixeltype)
            self.assertEqual(ants_img.pixeltype, pixeltype)
            self.assertTrue(np.allclose(ants_img.spacing, self.img.header.get_zooms(), atol=1e-5))
            # Values match the data cast to the requested type (integer
            # types truncate by design; float/double are exact here).
            expected = self.img.get_fdata().astype(itk_to_np[pixeltype])
            self.assertTrue(np.allclose(expected, ants_img.numpy(), atol=1e-5))
        for pixeltype in ("uint8", "uint32", "float32", "float64"):
            with self.assertRaises(ValueError):
                ants.from_nibabel(self.img, pixeltype=pixeltype)

    def test_affine_ras_lps_convention(self):
        # RAS+ (nibabel) -> LPS+ (ANTsPy): x and y world axes flip sign
        ants_img = ants.from_nibabel(self.img)

        self.assertTrue(np.allclose(ants_img.spacing, self.img.header.get_zooms(), atol=1e-5))
        self.assertAlmostEqual(ants_img.origin[0], -1.0 * self.affine_mat[0, 3], places=5)
        self.assertAlmostEqual(ants_img.origin[1], -1.0 * self.affine_mat[1, 3], places=5)
        self.assertAlmostEqual(ants_img.origin[2], self.affine_mat[2, 3], places=5)
        self.assertTrue(np.allclose(ants_img.direction, self.ants_direction, atol=1e-5))

    def test_sform_preferred_over_qform(self):
        # sform and qform disagree: nibabel's .affine (and therefore
        # from_nibabel) must follow the sform when sform_code > 0.
        # NOTE: use the image-level setters -- setting the transform
        # on the header alone does not update nibabel's cached .affine.
        img = nib.nifti1.Nifti1Image(self.img.get_fdata(), affine=self.affine_mat)
        img.header.set_xyzt_units('mm', 'sec')
        img.set_qform(self.qform_affine)

        # nibabel writes the sform with code 2 ('aligned')
        self.assertEqual(img.header['sform_code'], 2)
        self.assertTrue(np.allclose(img.affine, self.affine_mat, atol=1e-5))
        self.assertFalse(np.allclose(img.affine, self.qform_affine, atol=1e-5))

        ants_img = ants.from_nibabel(img)
        self.assertTrue(np.allclose(ants_img.spacing, self.img.header.get_zooms(), atol=1e-5))
        self.assertAlmostEqual(ants_img.origin[0], -1.0 * self.affine_mat[0, 3], places=5)
        self.assertAlmostEqual(ants_img.origin[1], -1.0 * self.affine_mat[1, 3], places=5)
        self.assertAlmostEqual(ants_img.origin[2], self.affine_mat[2, 3], places=5)
        self.assertTrue(np.allclose(ants_img.direction, self.ants_direction, atol=1e-5))

    def test_qform_used_when_sform_absent(self):
        # sform_code == 0: nibabel's .affine falls back to the qform,
        # and from_nibabel must follow it.
        # NOTE: use the image-level setters -- setting the transform
        # on the header alone does not update nibabel's cached .affine.
        img = nib.nifti1.Nifti1Image(self.img.get_fdata(), affine=self.affine_mat)
        img.header.set_xyzt_units('mm', 'sec')
        img.set_sform(None, code=0)
        img.set_qform(self.qform_affine)

        self.assertEqual(img.header['sform_code'], 0)
        self.assertTrue(np.allclose(img.affine, self.qform_affine, atol=1e-5))

        ants_img = ants.from_nibabel(img)
        q_lps = ants.nifti_utils._ras_to_lps_affine(self.qform_affine)
        _, q_direction = ants.nifti_utils._spacing_and_dirs_from_affine(q_lps[:3, :3])
        self.assertTrue(np.allclose(ants_img.spacing, self.spacing, atol=1e-5))
        self.assertAlmostEqual(ants_img.origin[0], -1.0 * self.qform_affine[0, 3], places=5)
        self.assertAlmostEqual(ants_img.origin[1], -1.0 * self.qform_affine[1, 3], places=5)
        self.assertAlmostEqual(ants_img.origin[2], self.qform_affine[2, 3], places=5)
        self.assertTrue(np.allclose(ants_img.direction, q_direction, atol=1e-5))

    def test_to_nibabel_writes_sform(self):
        ants_img = ants.from_nibabel(self.img)
        nib_img = ants.to_nibabel(ants_img)

        # The geometry is written as the sform (code 2, 'aligned') ...
        self.assertEqual(nib_img.header['sform_code'], 2)
        self.assertTrue(np.allclose(nib_img.get_sform(), nib_img.affine, atol=1e-5))
        # ... with a matching qform derived from it (quaternion fields
        # are float32, so allow a looser tolerance here).
        self.assertTrue(np.allclose(nib_img.get_qform(), nib_img.affine, atol=1e-4))

    def test_orientation_roundtrip(self):
        # A permuted / flipped (but proper, det +1) orientation must
        # round-trip exactly through the short names.
        R_perm = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float)
        self.assertAlmostEqual(np.linalg.det(R_perm), 1.0, places=5)
        affine_perm = np.eye(4)
        affine_perm[:3, :3] = R_perm @ np.diag(self.spacing)
        affine_perm[:3, 3] = np.array((4.0, -2.0, 9.0))

        img = nib.nifti1.Nifti1Image(self.img.get_fdata(), affine=affine_perm)
        img.header.set_xyzt_units('mm', 'sec')

        ants_img = ants.from_nibabel(img)
        nib_img = ants.to_nibabel(ants_img)

        self.assertTrue(np.allclose(img.get_fdata(), nib_img.get_fdata(), atol=1e-5))
        self.assertTrue(np.allclose(img.affine, nib_img.affine, atol=1e-5))

    def test_timeseries_roundtrip(self):
        data = np.stack([self.img.get_fdata()] * 3, axis=-1)
        nib_img_ts = nib.nifti1.Nifti1Image(data, self.img.affine)
        nib_img_ts.header.set_xyzt_units('mm', 'sec')
        time_origin = 2.0
        nib_img_ts.header['toffset'] = time_origin

        ants_img = ants.from_nibabel(nib_img_ts)
        self.assertEqual(ants_img.dimension, 4)
        self.assertAlmostEqual(ants_img.origin[-1], time_origin, places=5)

        nib_img2 = ants.to_nibabel(ants_img)
        self.assertEqual(nib_img2.ndim, 4)
        self.assertTrue(np.allclose(nib_img_ts.get_fdata(), nib_img2.get_fdata(), atol=1e-5))
        self.assertTrue(np.allclose(nib_img_ts.affine, nib_img2.affine, atol=1e-5))
        self.assertTrue(np.allclose(nib_img2.header['toffset'], time_origin, atol=1e-5))


class _FakeNiftiHeader:
    """Minimal stand-in for a nibabel header (no nibabel import needed)."""

    def __init__(self, zooms):
        self._zooms = tuple(zooms)

    def get_xyzt_units(self):
        return ("mm", "sec")

    def set_xyzt_units(self, *args):
        pass

    def get_zooms(self):
        return self._zooms

    def __getitem__(self, key):
        raise KeyError(key)


class _FakeNiftiImage:
    """Minimal stand-in for a nibabel image (no nibabel import needed)."""

    def __init__(self, data, affine, zooms):
        self._data = np.asarray(data, dtype=float)
        self.affine = np.asarray(affine, dtype=float)
        self.header = _FakeNiftiHeader(zooms)
        self.ndim = 3

    def get_fdata(self, dtype=None):
        return self._data.astype(dtype) if dtype is not None else self._data


class TestModule_convert_nibabel_no_nibabel(unittest.TestCase):
    """from_nibabel works with no nibabel installed; to_nibabel fails cleanly.

    Deliberately NOT skipped when nibabel is missing: these tests prove
    nibabel is an optional dependency for this module.
    """

    def test_from_nibabel_needs_no_nibabel_import(self):
        data = np.arange(24, dtype=float).reshape((2, 3, 4))
        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        affine[:3, 3] = [10.0, -20.0, 30.0]
        fake = _FakeNiftiImage(data, affine, zooms=(2.0, 2.0, 2.0))

        # Hide nibabel entirely: from_nibabel must not import it.
        with patch.dict(sys.modules, {"nibabel": None, "nibabel.nifti1": None}):
            ants_img = ants.from_nibabel(fake)

        self.assertTrue(np.allclose(ants_img.numpy(), data, atol=1e-5))
        self.assertTrue(np.allclose(ants_img.spacing, [2.0, 2.0, 2.0], atol=1e-5))
        # RAS+ -> LPS+: x and y origin flip sign
        self.assertTrue(np.allclose(ants_img.origin, [-10.0, 20.0, 30.0], atol=1e-5))

    def test_to_nibabel_without_nibabel_raises_helpful_error(self):
        ants_img = ants.from_numpy(np.zeros((4, 4, 4), dtype="float32"))

        with patch.dict(sys.modules, {"nibabel": None, "nibabel.nifti1": None}):
            with self.assertRaises(ImportError) as ctx:
                ants.to_nibabel(ants_img)

        self.assertIn("pip install nibabel", str(ctx.exception))


class TestImageMaskingAndLabelMorphology(unittest.TestCase):
    def test_binarize_mask_preserves_negative_and_small_nonzero_values(self):
        image = ants.from_numpy(np.array([[-2., 0., .1, 1.]], dtype='float32'))
        mask = ants.from_numpy(np.ones((1, 4), dtype='float32'))
        np.testing.assert_array_equal(ants.mask_image(image, mask, binarize=True).numpy(), [[1, 0, 1, 1]])

    def test_label_morphology_preserves_labels_and_honors_single_label_list(self):
        data = np.zeros((15, 15), dtype='float32')
        data[3:6, 3:6] = 1
        data[9:12, 9:12] = 3
        image = ants.from_numpy(data)
        for op in ('MD', 'MC'):
            result = ants.multi_label_morphology(image, op, 1).numpy()
            np.testing.assert_array_equal(result[data != 0], data[data != 0])
        result = ants.multi_label_morphology(image, 'MD', 1, label_list=[1]).numpy()
        np.testing.assert_array_equal(result == 3, data == 3)
        self.assertGreater(np.sum(result == 1), np.sum(data == 1))
        result = ants.multi_label_morphology(image, 'MD', 1, dilation_mask=image * 0 + 1).numpy()
        np.testing.assert_array_equal(result[data != 0], data[data != 0])


class TestModule_utils_threads(unittest.TestCase):
    def setUp(self):
        self.start_threads = ants.get_itk_default_num_threads()
        self.max_threads = ants.get_itk_max_num_threads()
        self.threader = ants.get_itk_default_threader()
        if self.threader == 'unknown':
            self.threader = 'pool'

    def tearDown(self):
        ants.set_itk_default_threader(self.threader)
        ants.set_itk_max_num_threads(self.max_threads)
        ants.set_itk_default_num_threads(self.start_threads)

    def test_default_num_threads(self):
        ants.set_itk_max_num_threads(max(3, self.max_threads))

        ants.set_itk_default_num_threads(2)
        self.assertEqual(2, ants.get_itk_default_num_threads())
        ants.set_itk_default_num_threads(3)
        self.assertEqual(3, ants.get_itk_default_num_threads())

    def test_max_num_threads(self):
        ants.set_itk_max_num_threads(8)
        self.assertEqual(8, ants.get_itk_max_num_threads())

        ants.set_itk_default_num_threads(5)
        self.assertEqual(5, ants.get_itk_default_num_threads())

        ants.set_itk_default_num_threads(12)
        self.assertEqual(8, ants.get_itk_default_num_threads())

        ants.set_itk_max_num_threads(4)
        self.assertEqual(4, ants.get_itk_max_num_threads())
        self.assertEqual(4, ants.get_itk_default_num_threads())

    def test_default_threader(self):
        ants.set_itk_default_threader('pool')
        self.assertEqual('pool', ants.get_itk_default_threader())
        ants.set_itk_default_threader('platform')
        self.assertEqual('platform', ants.get_itk_default_threader())
        ants.set_itk_default_threader('TBB')
        self.assertEqual('TBB', ants.get_itk_default_threader())
        ants.set_itk_default_threader('pool')
        self.assertEqual('pool', ants.get_itk_default_threader())


if __name__ == "__main__":
    run_tests()
