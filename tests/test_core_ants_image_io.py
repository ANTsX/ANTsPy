"""
Test ants_image.py

nptest.assert_allclose
self.assertEqual
self.assertTrue


"""

import json
import importlib
import os
import unittest
import warnings
from unittest.mock import patch
from common import run_tests
from tempfile import mktemp, TemporaryDirectory

import numpy as np

import numpy.testing as nptest

import ants

class TestFromNumpyPrecisionWarning(unittest.TestCase):

    def setUp(self):
        image_io = importlib.import_module('ants.core.ants_image_io')
        state = patch.object(image_io, '_from_numpy_precision_warning_emitted', False)
        state.start()
        self.addCleanup(state.stop)

    def test_potentially_lossy_dtypes_warn(self):
        image_io = importlib.import_module('ants.core.ants_image_io')
        for dtype in ('int32', 'int64', 'float64'):
            with self.subTest(dtype=dtype), patch.object(
                    image_io, '_from_numpy_precision_warning_emitted', False):
                # These values are exact even in float32: detection uses only dtype.
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    img = ants.from_numpy(np.ones((2, 3), dtype=dtype))
                self.assertEqual(img.dtype, 'float32')
                self.assertEqual(len(caught), 1)
                self.assertIs(caught[0].category, UserWarning)

    def test_warning_is_not_repeated_across_dtypes(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            for dtype in ('float64', 'int32', 'int64', 'float64'):
                ants.from_numpy(np.ones((2, 3), dtype=dtype))
        self.assertEqual(len(caught), 1)

    def test_lossless_and_explicit_conversions_do_not_consume_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            for dtype in ('bool', 'uint8', 'int8', 'int16', 'uint16',
                          'uint32', 'float16', 'float32'):
                ants.from_numpy(np.ones((2, 3), dtype=dtype))
            for pixeltype in ('uint8', 'uint32', 'float32', 'float64',
                              'unsigned char', 'unsigned int', 'float', 'double'):
                ants.from_numpy(np.ones((2, 3), dtype='float64'), pixeltype=pixeltype)
            self.assertEqual(len(caught), 0)
            ants.from_numpy(np.ones((2, 3), dtype='float64'))
        self.assertEqual(len(caught), 1)

class TestModule_ants_image_io(unittest.TestCase):

    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data('r16')).clone('float')
        img3d = ants.image_read(ants.get_ants_data('mni')).clone('float')
        arr2d = np.random.randn(69,70).astype('float32')
        arr3d = np.random.randn(69,70,71).astype('float32')
        vecimg2d = ants.from_numpy(np.random.randn(69,70,4), has_components=True)
        vecimg3d = ants.from_numpy(np.random.randn(69,70,71,2), has_components=True)
        self.imgs = [img2d, img3d]
        self.arrs = [arr2d, arr3d]
        self.vecimgs = [vecimg2d, vecimg3d]
        self.pixeltypes = ['unsigned char', 'unsigned int', 'float']

    def tearDown(self):
        pass

    def test_from_numpy(self):
        self.setUp()

        # no physical space info
        for arr in self.arrs:
            img = ants.from_numpy(arr)

            self.assertTrue(img.dimension, arr.ndim)
            self.assertTrue(img.shape, arr.shape)
            self.assertTrue(img.dtype, arr.dtype.name)
            nptest.assert_allclose(img.numpy(), arr)

            new_origin = tuple([6.9]*arr.ndim)
            new_spacing = tuple([3.6]*arr.ndim)
            new_direction = np.eye(arr.ndim)*9.6
            img2 = ants.from_numpy(arr, origin=new_origin, spacing=new_spacing, direction=new_direction)

            self.assertEqual(img2.origin, new_origin)
            self.assertEqual(img2.spacing, new_spacing)
            nptest.assert_allclose(img2.direction, new_direction)

        # test with components
        arr2d_components = np.random.randn(69,70,4).astype('float32')
        img = ants.from_numpy(arr2d_components, has_components=True)
        self.assertEqual(img.components, arr2d_components.shape[-1])
        nptest.assert_allclose(arr2d_components, img.numpy())

    def test_from_numpy_dtypes(self):
        # Test supported dtypes
        arr_src = 255.0 * np.random.randn(5, 5)
        arr_src = arr_src.astype('float32')

        for dtype in ['uint8', 'uint32', 'float32', 'float64']:
            arr = arr_src
            if (dtype == 'uint8') or (dtype == 'uint32'):
                arr = np.abs(arr)
            arr = arr.astype(dtype)
            img = ants.from_numpy(arr)
            if dtype == 'float64':
                # float64 is cast to float32
                self.assertEqual(img.dtype, 'float32')
            else:
                self.assertEqual(img.dtype, dtype)

            nptest.assert_allclose(img.numpy(), arr)

        # Test unsupported dtypes that can be cast without loss of precision
        for dtype in ['bool', 'int8', 'int16', 'int32', 'uint16', 'float16']:
            arr = arr_src
            if dtype == 'bool':
                arr = arr > 0
            elif dtype == 'uint16':
                arr = np.abs(arr)
            arr = arr.astype(dtype)

            img = ants.from_numpy(arr)
            expected_dtype = ants.core._pixel_types._get_best_supported_dtype(dtype)
            self.assertEqual(img.dtype, expected_dtype)
            nptest.assert_allclose(img.numpy(), arr.astype(expected_dtype))

        # Test we can get an explictly requested supported dtype
        for dtype in ['uint8', 'uint32', 'float32', 'float64']:
            arr = arr_src
            if (dtype == 'uint8') or (dtype == 'uint32'):
                arr = np.abs(arr)
            img = ants.from_numpy(arr, pixeltype=dtype)
            self.assertEqual(img.dtype, dtype)
            nptest.assert_allclose(img.numpy(), arr.astype(dtype))

        # Test unsupported dtype that cannot be cast
        with self.assertRaises(ValueError):
            arr = np.random.randn(5, 5).astype('complex64')
            img = ants.from_numpy(arr)

        # Test unsupported explicit type
        with self.assertRaises(ValueError):
            img = ants.from_numpy(arr_src, pixeltype='int32')

    def test_make_image(self):
        self.setUp()

        for arr in self.arrs:
            voxval = 6.
            img = ants.make_image(arr.shape, voxval=voxval)
            self.assertTrue(img.dimension, arr.ndim)
            self.assertTrue(img.shape, arr.shape)
            nptest.assert_allclose(img.mean(), voxval)

            new_origin = tuple([6.9]*arr.ndim)
            new_spacing = tuple([3.6]*arr.ndim)
            new_direction = np.eye(arr.ndim)*9.6
            img2 = ants.make_image(arr.shape, voxval=voxval, origin=new_origin, spacing=new_spacing, direction=new_direction)

            self.assertTrue(img2.dimension, arr.ndim)
            self.assertTrue(img2.shape, arr.shape)
            nptest.assert_allclose(img2.mean(), voxval)
            self.assertEqual(img2.origin, new_origin)
            self.assertEqual(img2.spacing, new_spacing)
            nptest.assert_allclose(img2.direction, new_direction)

            for ptype in self.pixeltypes:
                img = ants.make_image(arr.shape, voxval=1., pixeltype=ptype)
                self.assertEqual(img.pixeltype, ptype)

        # test with components
        img = ants.make_image((69,70,4), has_components=True)
        self.assertEqual(img.components, 4)
        self.assertEqual(img.dimension, 2)
        nptest.assert_allclose(img.mean(), 0.)

        img = ants.make_image((69,70,71,4), has_components=True)
        self.assertEqual(img.components, 4)
        self.assertEqual(img.dimension, 3)
        nptest.assert_allclose(img.mean(), 0.)

        # set from image
        for img in self.imgs:
            mask = ants.image_clone(  img > img.mean(), pixeltype = 'float' )
            arr = img[mask]
            img2 = ants.make_image(mask, voxval=arr)
            nptest.assert_allclose(img2.numpy(), (img*mask).numpy())
            self.assertTrue(ants.image_physical_space_consistency(img2,mask))

            # set with arr.ndim > 1
            img2 = ants.make_image(mask, voxval=np.expand_dims(arr,-1))
            nptest.assert_allclose(img2.numpy(), (img*mask).numpy())
            self.assertTrue(ants.image_physical_space_consistency(img2,mask))

    def test_make_image_mask_scalar_and_sequence_values(self):
        data = np.array([[2, 0], [-4, 3]], dtype='float32')
        mask = ants.from_numpy(data, origin=(10, 20), spacing=(2, 3),
                               direction=np.array([[0, -1], [1, 0]]))
        selected = data > 0
        cases = [
            (3, [3, 3]),
            (2.5, [2.5, 2.5]),
            (np.int64(3), [3, 3]),
            (np.float32(2.5), [2.5, 2.5]),
            ([2.5], [2.5, 2.5]),
            ((2.5,), [2.5, 2.5]),
            (np.array([2.5]), [2.5, 2.5]),
            ([2.5, 3.5], [2.5, 3.5]),
            ((2.5, 3.5), [2.5, 3.5]),
            (np.array([2.5, 3.5]), [2.5, 3.5]),
            (np.array([[2.5], [3.5]]), [2.5, 3.5]),
        ]
        for values, expected_values in cases:
            with self.subTest(type=type(values).__name__, values=values):
                result = ants.make_image(mask, voxval=values)
                expected = data.copy()
                expected[selected] = expected_values
                nptest.assert_array_equal(result.numpy(), expected)
                nptest.assert_array_equal(mask.numpy(), data)
                self.assertEqual(result.origin, mask.origin)
                self.assertEqual(result.spacing, mask.spacing)
                nptest.assert_array_equal(result.direction, mask.direction)

    def test_make_image_mask_rejects_wrong_number_of_values(self):
        mask = ants.from_numpy(np.array([[1, 0], [0, 1]], dtype='float32'))
        for values in ([], (), np.array([]), [1, 2, 3], (1, 2, 3),
                       np.array([1, 2, 3]), np.array([[1, 2, 3]])):
            with self.subTest(type=type(values).__name__, values=values):
                with self.assertRaises(ValueError):
                    ants.make_image(mask, voxval=values)

    def test_matrix_to_images(self):
        # def matrix_to_images(data_matrix, mask):
        for img in self.imgs:
            imgmask = ants.image_clone(  img > img.mean(), pixeltype = 'float' )
            data = img[imgmask]
            dataflat = data.reshape(1,-1)
            mat = np.vstack([dataflat,dataflat]).astype('float32')
            imglist = ants.matrix_to_images(mat, imgmask)
            for result in imglist:
                self.assertEqual(result.pixeltype, 'float')
            nptest.assert_allclose((img*imgmask).numpy(), imglist[0].numpy())
            nptest.assert_allclose((img*imgmask).numpy(), imglist[1].numpy())
            self.assertTrue(ants.image_physical_space_consistency(img,imglist[0]))
            self.assertTrue(ants.image_physical_space_consistency(img,imglist[1]))

            # go back to matrix
            mat2 = ants.images_to_matrix(imglist, imgmask)
            nptest.assert_allclose(mat, mat2)

            # test with matrix.ndim > 2
            img = img.clone()
            img.set_direction(img.direction*2)
            imgmask = ants.image_clone(  img > img.mean(), pixeltype = 'float' )
            arr = (img*imgmask).numpy()
            arr = arr[arr>=0.5]
            arr2 = arr.copy()
            mat = np.stack([arr,arr2])
            imglist = ants.matrix_to_images(mat, imgmask)
            for im in imglist:
                self.assertEqual(im.pixeltype, 'float')
                self.assertTrue(ants.allclose(im, imgmask*img))
                self.assertTrue(ants.image_physical_space_consistency(im, imgmask))

            # test for wrong number of voxels
            #with self.assertRaises(Exception):
            #    arr = (img*imgmask).numpy()
            #    arr = arr[arr>0.5]
            #    arr2 = arr.copy()
            #    mat = np.stack([arr,arr2])
            #    imglist = ants.matrix_to_images(mat, img)

    def test_matrix_to_images_pixeltype(self):
        dtypes = {'unsigned char': np.uint8, 'unsigned int': np.uint32,
                  'float': np.float32, 'double': np.float64}
        for shape in ((3, 4), (3, 4, 2)):
            mask_data = (np.indices(shape).sum(axis=0) % 3 == 0).astype(np.float32)
            count = np.count_nonzero(mask_data)
            matrix = np.stack([np.arange(count) + 0.25, np.arange(count) + 1 + 2**-30])
            for mask_pixeltype in ('unsigned char', 'double'):
                mask = ants.from_numpy(mask_data, pixeltype=mask_pixeltype,
                                       origin=tuple(range(len(shape))),
                                       spacing=tuple(1 + i / 2 for i in range(len(shape))))
                for pixeltype in (None, 'float', 'double', 'unsigned char', 'unsigned int'):
                    with self.subTest(shape=shape, mask_pixeltype=mask_pixeltype, pixeltype=pixeltype):
                        kwargs = {} if pixeltype is None else {'pixeltype': pixeltype}
                        results = ants.matrix_to_images(matrix, mask, **kwargs)
                        expected_pixeltype = 'float' if pixeltype is None else pixeltype
                        self.assertEqual(len(results), len(matrix))
                        for row, result in zip(matrix, results):
                            self.assertEqual(result.pixeltype, expected_pixeltype)
                            self.assertEqual(result.numpy().dtype, np.dtype(dtypes[expected_pixeltype]))
                            nptest.assert_array_equal(result[mask], row.astype(dtypes[expected_pixeltype]))
                            self.assertTrue(ants.image_physical_space_consistency(result, mask))

    def test_images_to_matrix(self):
        # def images_to_matrix(image_list, mask=None, sigma=None, epsilon=0):
        for img in self.imgs:
            mask = ants.image_clone(  img > img.mean(), pixeltype = 'float' )
            imglist = [img.clone(),img.clone(),img.clone()]
            imgmat = ants.images_to_matrix(imglist, mask=mask)
            self.assertTrue(imgmat.shape[0] == len(imglist))
            self.assertTrue(imgmat.shape[1] == (mask>0).sum())
            self.assertTrue(np.allclose(img[mask], imgmat[0,:]))

            # go back to images
            imglist2 = ants.matrix_to_images(imgmat, mask)
            for i1,i2 in zip(imglist,imglist2):
                self.assertEqual(i2.pixeltype, 'float')
                self.assertTrue(ants.image_physical_space_consistency(i1,i2))
                nptest.assert_allclose(i1.numpy()*mask.numpy(),i2.numpy())

            if img.dimension == 2:
                # with sigma
                mask = ants.image_clone(  img > img.mean(), pixeltype = 'float' )
                imglist = [img.clone(),img.clone(),img.clone()]
                imgmat = ants.images_to_matrix(imglist, mask=mask, sigma=2.)

                # with no mask
                imgmat = ants.images_to_matrix(imglist)

                # Mask not binary
                mask = ants.image_clone(  img / img.mean(), pixeltype = 'float' )
                imgmat = ants.images_to_matrix(imglist, mask=mask, epsilon=1)

                # with mask of different shape
                s = [65]*img.dimension
                mask2 = ants.from_numpy(np.random.randn(*s), spacing=[4.0, 4.0])
                mask2 = mask2 > mask2.mean()
                imgmat = ants.images_to_matrix(imglist, mask=mask2)
                self.assertTrue(imgmat.shape[0] == len(imglist))
                self.assertTrue(imgmat.shape[1] == (mask2>0).sum())



    def test_timeseries_to_matrix(self):
        img = ants.make_image( (10,10,10,5 ) )
        mat = ants.timeseries_to_matrix( img )

        img = ants.make_image( (10,10,10,5 ) )
        mask = ants.ndimage_to_list( img )[0] * 0
        mask[ 4:8, 4:8, 4:8 ] = 1
        mat = ants.timeseries_to_matrix( img, mask = mask )
        img2 = ants.matrix_to_timeseries( img,  mat, mask)

    def test_matrix_to_timeseries_default_mask(self):
        # With 4 time points, a first axis of length 4 gives a mask with the right
        # number of voxels even if it is sliced along the wrong axis
        for shape in [(5, 6, 7, 4), (4, 6, 7, 4), (5, 6, 4)]:
            arr = np.arange(np.prod(shape), dtype='float32').reshape(shape)
            img = ants.from_numpy(arr)
            mat = ants.timeseries_to_matrix(img)
            self.assertEqual(mat.shape, (shape[-1], np.prod(shape[:-1])))
            img2 = ants.matrix_to_timeseries(img, mat)
            nptest.assert_array_equal(img2.numpy(), arr)

    def test_image_header_info(self):
        # def image_header_info(filename):
        for img in self.imgs:
            img.set_spacing([6.9]*img.dimension)
            img.set_origin([3.6]*img.dimension)
            tmpfile = mktemp(suffix='.nii.gz')
            ants.image_write(img, tmpfile)

            info = ants.image_header_info(tmpfile)
            self.assertEqual(info['dimensions'], img.shape)
            nptest.assert_allclose(info['direction'], img.direction)
            self.assertEqual(info['nComponents'], img.components)
            self.assertEqual(info['nDimensions'], img.dimension)
            self.assertEqual(info['origin'], img.origin)
            self.assertEqual(info['pixeltype'], img.pixeltype)
            self.assertEqual(info['pixelclass'], 'vector' if img.has_components else 'scalar')
            self.assertEqual(info['spacing'], img.spacing)

            try:
                os.remove(tmpfile)
            except:
                pass

        # test on vector image
        img = ants.from_numpy(np.random.randn(69,60,4).astype('float32'), has_components=True)
        tmpfile = mktemp(suffix='.nii.gz')
        ants.image_write(img, tmpfile)
        info = ants.image_header_info(tmpfile)
        self.assertEqual(info['dimensions'], img.shape)
        nptest.assert_allclose(info['direction'], img.direction)
        self.assertEqual(info['nComponents'], img.components)
        self.assertEqual(info['nDimensions'], img.dimension)
        self.assertEqual(info['origin'], img.origin)
        self.assertEqual(info['pixeltype'], img.pixeltype)
        self.assertEqual(info['pixelclass'], 'vector' if img.has_components else 'scalar')
        self.assertEqual(info['spacing'], img.spacing)


        img = ants.from_numpy(np.random.randn(69,60,70,2).astype('float32'), has_components=True)
        tmpfile = mktemp(suffix='.nii.gz')
        ants.image_write(img, tmpfile)
        info = ants.image_header_info(tmpfile)
        self.assertEqual(info['dimensions'], img.shape)
        nptest.assert_allclose(info['direction'], img.direction)
        self.assertEqual(info['nComponents'], img.components)
        self.assertEqual(info['nDimensions'], img.dimension)
        self.assertEqual(info['origin'], img.origin)
        self.assertEqual(info['pixeltype'], img.pixeltype)
        self.assertEqual(info['pixelclass'], 'vector' if img.has_components else 'scalar')
        self.assertEqual(info['spacing'], img.spacing)

        # non-existant file
        with self.assertRaises(Exception):
            tmpfile = mktemp(suffix='.nii.gz')
            ants.image_header_info(tmpfile)

    def test_image_header_direction_matches_image_read(self):
        with TemporaryDirectory() as directory:
            for dimension in (2, 3, 4):
                direction = np.eye(dimension)
                direction[:2, :2] = [[0, -1], [1, 0]]
                for components in (None, 3):
                    shape = (3,) * dimension
                    if components is not None:
                        shape += (components,)
                    img = ants.from_numpy(
                        np.zeros(shape, dtype=np.float32), direction=direction,
                        has_components=components is not None)
                    for suffix in ('.mha', '.nii.gz'):
                        with self.subTest(dimension=dimension, components=components,
                                          suffix=suffix):
                            filename = os.path.join(directory, 'direction' + suffix)
                            ants.image_write(img, filename)
                            restored = ants.image_read(filename)
                            info = ants.image_header_info(filename)
                            nptest.assert_allclose(restored.direction, direction)
                            nptest.assert_allclose(info['direction'], restored.direction)

    def test_image_clone(self):
        for img in self.imgs:
            img = ants.image_clone(img, 'unsigned char')
            orig_ptype = img.pixeltype
            for ptype in self.pixeltypes:
                imgcloned = ants.image_clone(img, ptype)
                self.assertTrue(ants.image_physical_space_consistency(img,imgcloned))
                nptest.assert_allclose(img.numpy(), imgcloned.numpy())
                self.assertEqual(imgcloned.pixeltype, ptype)
                self.assertEqual(img.pixeltype, orig_ptype)

        for img in self.vecimgs:
            img = img.clone('unsigned char')
            orig_ptype = img.pixeltype
            for ptype in self.pixeltypes:
                imgcloned = ants.image_clone(img, ptype)
                self.assertTrue(ants.image_physical_space_consistency(img,imgcloned))
                self.assertEqual(imgcloned.components, img.components)
                nptest.assert_allclose(img.numpy(), imgcloned.numpy())
                self.assertEqual(imgcloned.pixeltype, ptype)
                self.assertEqual(img.pixeltype, orig_ptype)

    def test_image_read_write(self):
        # def image_read(filename, dimension=None, pixeltype='float'):
        # def image_write(image, filename):

        # test scalar images
        for img in self.imgs:
            img = (img - img.min()) / (img.max() - img.min())
            img = img * 255.
            img = img.clone('unsigned char')
            for ptype in self.pixeltypes:
                img = img.clone(ptype)
                tmpfile = mktemp(suffix='.nii.gz')
                ants.image_write(img, tmpfile)

                img2 = ants.image_read(tmpfile)
                self.assertTrue(ants.image_physical_space_consistency(img,img2))
                self.assertEqual(img2.components, img.components)
                nptest.assert_allclose(img.numpy(), img2.numpy())

            # unsupported ptype
            with self.assertRaises(Exception):
                ants.image_read(tmpfile, pixeltype='not-suppoted-ptype')

        # test vector images
        for img in self.vecimgs:
            img = (img - img.min()) / (img.max() - img.min())
            img = img * 255.
            img = img.clone('unsigned char')
            for ptype in self.pixeltypes:
                img = img.clone(ptype)
                tmpfile = mktemp(suffix='.nii.gz')
                ants.image_write(img, tmpfile)

                img2 = ants.image_read(tmpfile)
                self.assertTrue(ants.image_physical_space_consistency(img,img2))
                self.assertEqual(img2.components, img.components)
                nptest.assert_allclose(img.numpy(), img2.numpy())

        # test saving/loading as npy
        for img in self.imgs:
            tmpfile = mktemp(suffix='.npy')
            ants.image_write(img, tmpfile)
            img2 = ants.image_read(tmpfile)

            self.assertTrue(ants.image_physical_space_consistency(img,img2))
            self.assertEqual(img2.components, img.components)
            nptest.assert_allclose(img.numpy(), img2.numpy())

            # with no json header
            arr = img.numpy()
            tmpfile = mktemp(suffix='.npy')
            np.save(tmpfile, arr)
            img2 = ants.image_read(tmpfile)
            nptest.assert_allclose(img.numpy(), img2.numpy())

        # non-existant file
        with self.assertRaises(ValueError):
            tmpfile = mktemp(suffix='.nii.gz')
            ants.image_read(tmpfile)

        # Test empty file
        with self.assertRaises(RuntimeError):
            tmpfile = mktemp(suffix='.nii.gz')
            open(tmpfile, 'a').close()
            ants.image_read(tmpfile)


    def test_image_from_numpy_shape(self):
        arr = np.random.randn(1,9,1).astype('float32')
        img = ants.from_numpy(arr)
        self.assertEqual(img.shape, arr.shape)
        nptest.assert_allclose(img.numpy(), arr)

        arr = np.random.randn(2,3,4).astype('float32')
        img = ants.from_numpy(arr)
        self.assertEqual(img.shape, arr.shape)
        nptest.assert_allclose(img.numpy(), arr)

        # Test special case where shape is (1,N), was getting transposed
        arr = np.random.randn(1,9).astype('float32')
        img = ants.from_numpy(arr)
        self.assertEqual(img.shape, arr.shape)
        nptest.assert_allclose(img.numpy(), arr)

        arr = np.random.randn(9,1).astype('float32')
        img = ants.from_numpy(arr)
        self.assertEqual(img.shape, arr.shape)
        nptest.assert_allclose(img.numpy(), arr)

class TestImagesToMatrix(unittest.TestCase):

    def test_resamples_different_shapes(self):
        for shape in [(2, 3), (2, 3, 4)]:
            for target_prefix in [(3, 2), (3, 3), (2, 3)]:
                target_shape = target_prefix + shape[2:]
                with self.subTest(shape=shape, target_shape=target_shape):
                    values = np.arange(np.prod(shape), dtype='float32').reshape(shape)
                    image = ants.from_numpy(values)
                    mask = ants.from_numpy(np.ones(target_shape, dtype='float32'))
                    images = [image, image * 2]
                    expected_images = images
                    if shape != target_shape:
                        target = mask.clone('float')
                        expected_images = [
                            ants.resample_image_to_target(img, target, interp_type='gaussian')
                            for img in images
                        ]

                    result = ants.images_to_matrix(images, mask=mask, resample_interp='gaussian')

                    nptest.assert_array_equal(
                        result, [img.numpy().ravel() for img in expected_images]
                    )


class TestNumpySidecars(unittest.TestCase):

    def setUp(self):
        self.array = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        self.header = dict(origin=(2.5, -1.0, 8.0), spacing=(0.5, 1.25, 2.0),
                           direction=[[0, -1, 0], [1, 0, 0], [0, 0, 1]])

    def test_npy_sidecar_round_trip(self):
        for name in ('image.npy', 'image.npy.copy.npy',
                     'directory.npy/image.npy', 'directory.npy/image.npy.copy.npy'):
            for has_components in (False, True):
                with self.subTest(name=name, has_components=has_components), TemporaryDirectory() as tmp:
                    filename = os.path.join(tmp, name)
                    os.makedirs(os.path.dirname(filename), exist_ok=True)
                    array = np.stack((self.array, self.array + 1), axis=-1) if has_components else self.array
                    image = ants.from_numpy(array, has_components=has_components, **self.header)

                    ants.image_write(image, filename)

                    sidecar = os.path.splitext(filename)[0] + '.json'
                    self.assertTrue(os.path.isfile(sidecar))
                    if filename.replace('.npy', '.json') != sidecar:
                        self.assertFalse(os.path.exists(filename.replace('.npy', '.json')))
                    restored = ants.image_read(filename)
                    nptest.assert_array_equal(restored.numpy(), array)
                    self.assertEqual(restored.origin, image.origin)
                    self.assertEqual(restored.spacing, image.spacing)
                    nptest.assert_array_equal(restored.direction, image.direction)
                    self.assertEqual(restored.components, image.components)
                    self.assertEqual(restored.dtype, image.dtype)

    def test_read_npy_sidecar_with_npy_in_parent_and_stem(self):
        with TemporaryDirectory() as tmp:
            directory = os.path.join(tmp, 'directory.npy')
            os.mkdir(directory)
            filename = os.path.join(directory, 'image.npy.copy.npy')
            np.save(filename, self.array)
            with open(os.path.join(directory, 'image.npy.copy.json'), 'w') as stream:
                json.dump(self.header, stream)
            wrong_directory = os.path.join(tmp, 'directory.json')
            os.mkdir(wrong_directory)
            with open(os.path.join(wrong_directory, 'image.json.copy.json'), 'w') as stream:
                stream.write('not the image metadata')

            restored = ants.image_read(filename)

            nptest.assert_array_equal(restored.numpy(), self.array)
            self.assertEqual(restored.origin, self.header['origin'])
            self.assertEqual(restored.spacing, self.header['spacing'])
            nptest.assert_array_equal(restored.direction, self.header['direction'])


    def test_read_ignores_legacy_npy_sidecar(self):
        for name in ('image.npy.copy.npy', 'directory.npy/image.npy.copy.npy'):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                filename = os.path.join(tmp, name)
                os.makedirs(os.path.dirname(filename), exist_ok=True)
                np.save(filename, self.array)
                legacy_sidecar = filename.replace('.npy', '.json')
                os.makedirs(os.path.dirname(legacy_sidecar), exist_ok=True)
                with open(legacy_sidecar, 'w') as stream:
                    json.dump(self.header, stream)

                restored = ants.image_read(filename)

                nptest.assert_array_equal(restored.numpy(), self.array)
                self.assertEqual(restored.origin, (0.0, 0.0, 0.0))
                self.assertEqual(restored.spacing, (1.0, 1.0, 1.0))
                nptest.assert_array_equal(restored.direction, np.eye(3))

    def test_read_npy_without_sidecar(self):
        for name in ('image.npy', 'directory.npy/image.npy.copy.npy'):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                filename = os.path.join(tmp, name)
                os.makedirs(os.path.dirname(filename), exist_ok=True)
                np.save(filename, self.array)

                restored = ants.image_read(filename)

                nptest.assert_array_equal(restored.numpy(), self.array)
                self.assertEqual(restored.origin, (0.0, 0.0, 0.0))
                self.assertEqual(restored.spacing, (1.0, 1.0, 1.0))
                nptest.assert_array_equal(restored.direction, np.eye(3))


if __name__ == '__main__':
    run_tests()
