"""
Test ants_image.py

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


class TestClass_AntsImageIndexing(unittest.TestCase):

    def setUp(self):
        pass
    def tearDown(self):
        pass

    def test_pixeltype_2d(self):
        img = ants.image_read(ants.get_data('r16'))
        for ptype in ['unsigned char', 'unsigned int', 'float', 'double']:
            img = img.clone(ptype)
            self.assertEqual(img.pixeltype, ptype)
            img2 = img[:10,:10]
            self.assertEqual(img2.pixeltype, ptype)

    def test_pixeltype_3d(self):
        img = ants.image_read(ants.get_data('mni'))
        for ptype in ['unsigned char', 'unsigned int', 'float', 'double']:
            img = img.clone(ptype)
            self.assertEqual(img.pixeltype, ptype)
            img2 = img[:10,:10,:10]
            self.assertEqual(img2.pixeltype, ptype)
            img3 = img[:10,:10,10]
            self.assertEqual(img3.pixeltype, ptype)

    def test_2d(self):
        img = ants.image_read(ants.get_data('r16'))

        img2 = img[:10,:10]
        self.assertEqual(img2.dimension, 2)
        img2 = img[:5,:5]
        self.assertEqual(img2.dimension, 2)

        img2 = img[1:20,1:10]
        self.assertEqual(img2.dimension, 2)
        img2 = img[:5,:5]
        self.assertEqual(img2.dimension, 2)
        img2 = img[:5,4:5]
        self.assertEqual(img2.dimension, 2)

        with self.assertRaisesRegex(ValueError, 'Empty slices'):
            img[5:5,5:5]

        # down to 1d
        arr = img[10,:]
        self.assertTrue(isinstance(arr, np.ndarray))

        # single value
        arr = img[10,10]

    def test_2d_image_index(self):
        img = ants.image_read(ants.get_data('r16'))
        idx = img > 200

        # acts like a mask
        img2 = img[idx]

    def test_invalid_index_types(self):
        invalid_indices = (
            True, False, np.bool_(True), np.bool_(False),
            5.0, np.float32(1), np.float64(1),
            '1', None, Ellipsis, [1], np.array([1]),
        )
        for shape in ((4, 5), (4, 5, 6)):
            img = ants.from_numpy(np.zeros(shape, dtype=np.float32))
            for invalid in invalid_indices:
                # Cover both native image extraction and paths that would
                # otherwise delegate to NumPy after integer indexing.
                for idx in (invalid, (slice(None), invalid), (1, invalid)):
                    with self.subTest(shape=shape, idx=repr(idx)):
                        with self.assertRaisesRegex(TypeError, 'integers or slices'):
                            img[idx]

    def test_image_mask_selection_and_assignment(self):
        for shape in ((4, 5), (4, 5, 6)):
            data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            img = ants.from_numpy(data.copy())
            mask = img > 10

            nptest.assert_array_equal(img[mask], data[data > 10])
            img[mask] = -1
            expected = data.copy()
            expected[data > 10] = -1
            nptest.assert_array_equal(img.numpy(), expected)

    def test_vector_image_mask_selection(self):
        pixeltypes = (('unsigned char', 'uint8'), ('unsigned int', 'uint32'),
                      ('float', 'float32'), ('double', 'float64'))
        for shape in ((3, 4), (3, 4, 5), (3, 4, 5, 2)):
            for components in (1, 3):
                for pixeltype, dtype in pixeltypes:
                    data = np.arange(np.prod(shape) * components).reshape(shape + (components,))
                    data = (data + 0.25).astype(dtype)
                    direction = np.eye(len(shape))
                    direction[:2, :2] = [[0, -1], [1, 0]]
                    img = ants.from_numpy(data, has_components=True, pixeltype=pixeltype,
                                          origin=tuple(range(len(shape))),
                                          spacing=tuple(1 + i / 2 for i in range(len(shape))),
                                          direction=direction)
                    for selection in ('none', 'all', 'mixed'):
                        if selection == 'none':
                            mask_data = np.zeros(shape, dtype=np.float32)
                        elif selection == 'all':
                            mask_data = np.ones(shape, dtype=np.float32)
                        else:
                            mask_data = (np.arange(np.prod(shape)).reshape(shape) % 3 - 1).astype('float32')
                        mask = ants.from_numpy(mask_data, origin=img.origin,
                                               spacing=img.spacing, direction=img.direction)
                        with self.subTest(shape=shape, components=components,
                                          pixeltype=pixeltype, selection=selection):
                            selected = img[mask]
                            expected = data[mask_data != 0]
                            self.assertIsInstance(selected, np.ndarray)
                            self.assertEqual(selected.shape, (int(np.count_nonzero(mask_data)), components))
                            self.assertEqual(selected.dtype, data.dtype)
                            nptest.assert_array_equal(selected, expected)
                            nptest.assert_array_equal(img[mask > 0], data[mask_data > 0])
                            selected[...] = 0
                            nptest.assert_array_equal(img.numpy(), data)

    def test_vector_image_voxel_and_line_selection(self):
        pixeltypes = (('unsigned char', 'uint8'), ('unsigned int', 'uint32'),
                      ('float', 'float32'), ('double', 'float64'))
        for shape in ((3, 4), (3, 4, 5), (3, 4, 5, 2)):
            for components in (1, 3):
                for pixeltype, dtype in pixeltypes:
                    data = np.arange(np.prod(shape) * components).reshape(shape + (components,))
                    data = (data + 0.25).astype(dtype)
                    img = ants.from_numpy(data, has_components=True, pixeltype=pixeltype)
                    indices = [tuple(np.int64(1) for _ in shape)]
                    for axis in range(len(shape)):
                        idx = [1] * len(shape)
                        idx[axis] = slice(1, None)
                        indices.append(tuple(idx))
                    # An omitted final spatial index is a full slice.
                    indices.append((1,) * (len(shape) - 1))
                    for idx in indices:
                        with self.subTest(shape=shape, components=components,
                                          pixeltype=pixeltype, idx=idx):
                            selected = img[idx]
                            expected = data[idx]
                            self.assertIsInstance(selected, np.ndarray)
                            self.assertEqual(selected.shape, expected.shape)
                            self.assertEqual(selected.dtype, data.dtype)
                            nptest.assert_array_equal(selected, expected)
                            selected[...] = 0
                            nptest.assert_array_equal(img.numpy(), data)

    def test_vector_image_mask_requires_consistent_geometry(self):
        for shape in ((3, 4), (3, 4, 5)):
            img = ants.from_numpy(np.ones(shape + (2,), dtype='float32'), has_components=True)
            for mismatch in ('origin', 'spacing', 'direction'):
                mask = ants.make_image(shape, 1)
                if mismatch == 'origin':
                    mask.set_origin([1] * len(shape))
                elif mismatch == 'spacing':
                    mask.set_spacing([2] * len(shape))
                else:
                    direction = np.eye(len(shape))
                    direction[0, 0] = -1
                    mask.set_direction(direction)
                with self.subTest(shape=shape, mismatch=mismatch):
                    with self.assertRaisesRegex(ValueError, 'physical space'):
                        img[mask]

    def test_vector_image_mask_selection_and_assignment(self):
        for components in (1, 3):
            data = np.arange(3 * 4 * 5 * components, dtype=np.float32).reshape(3, 4, 5, components)
            img = ants.from_numpy(data.copy(), has_components=True)
            mask_data = np.indices((3, 4, 5))[0] == 1
            mask = ants.from_numpy(mask_data)
            img[mask] = img[mask] + 100
            data[mask_data] += 100
            with self.subTest(components=components):
                nptest.assert_array_equal(img.numpy(), data)

    def test_unsupported_slice_steps(self):
        for shape in ((4, 5), (4, 5, 6), (4, 5, 6, 3)):
            img = ants.from_numpy(np.zeros(shape, dtype=np.float32))
            for axis in range(len(shape)):
                for step in (0, 2, -1, np.int64(2), np.int32(-1)):
                    for collapse in (False, True):
                        idx = [0 if collapse else slice(None)] * len(shape)
                        idx[axis] = slice(None, None, step)
                        with self.subTest(shape=shape, idx=idx):
                            with self.assertRaisesRegex(ValueError, 'Only unit-step slices'):
                                img[tuple(idx)]

    def test_invalid_slice_parameter_types(self):
        invalid_values = (True, np.bool_(False), 1.0, np.float32(1),
                          '1', np.array(1), [1])
        for shape in ((4, 5), (4, 5, 6)):
            img = ants.from_numpy(np.zeros(shape, dtype=np.float32))
            for field in range(3):
                for value in invalid_values:
                    bounds = [None, None, None]
                    bounds[field] = value
                    selection = slice(*bounds)
                    for idx in ((selection,), (1, selection)):
                        with self.subTest(shape=shape, idx=repr(idx)):
                            with self.assertRaisesRegex(TypeError, 'Slice .* must be an integer or None'):
                                img[idx]

    def test_empty_and_out_of_bounds_slices(self):
        for shape in ((4, 5), (4, 5, 6), (4, 5, 6, 3)):
            img = ants.from_numpy(np.zeros(shape, dtype=np.float32))
            for axis, size in enumerate(shape):
                cases = (
                    (slice(None, 0), ValueError, 'Empty slices'),
                    (slice(2, 2), ValueError, 'Empty slices'),
                    (slice(3, 2), ValueError, 'Empty slices'),
                    (slice(size, None), ValueError, 'Empty slices'),
                    (slice(None, -size), ValueError, 'Empty slices'),
                    (slice(-1, None), IndexError, 'Negative slice starts'),
                    (slice(size + 1, None), IndexError, 'Slice bounds are out of bounds'),
                    (slice(None, size + 1), IndexError, 'Slice bounds are out of bounds'),
                    (slice(None, -size - 1), IndexError, 'Slice bounds are out of bounds'),
                )
                for selection, error, message in cases:
                    for collapse in (False, True):
                        idx = [0 if collapse else slice(None)] * len(shape)
                        idx[axis] = selection
                        with self.subTest(shape=shape, idx=idx):
                            with self.assertRaisesRegex(error, message):
                                img[tuple(idx)]

    def test_out_of_bounds_integer_indices(self):
        for shape in ((4, 5), (4, 5, 6)):
            img = ants.from_numpy(np.zeros(shape, dtype=np.float32))
            for axis, size in enumerate(shape):
                for value in (-1, np.int64(-1), size, np.int64(size)):
                    for collapse in (False, True):
                        idx = [0 if collapse else slice(None)] * len(shape)
                        idx[axis] = value
                        message = 'Negative image indices' if value < 0 else 'out of bounds'
                        with self.subTest(shape=shape, idx=idx):
                            with self.assertRaisesRegex(IndexError, message):
                                img[tuple(idx)]

    def test_supported_slice_boundaries(self):
        for shape in ((4, 5), (4, 5, 6), (4, 5, 6, 3)):
            data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            img = ants.from_numpy(data)
            for axis, size in enumerate(shape):
                for selection in (slice(0, size, 1), slice(0, -1), slice(size - 1, size),
                                  slice(np.int64(1), np.int64(-1), np.int64(1))):
                    for collapse in (False, True):
                        idx = [0 if collapse else slice(None)] * len(shape)
                        idx[axis] = selection
                        with self.subTest(shape=shape, idx=idx):
                            result = img[tuple(idx)]
                            actual = result.numpy() if ants.is_image(result) else result
                            nptest.assert_array_equal(actual, data[tuple(idx)])

    def test_vector_slices_validate_each_component(self):
        data = np.arange(4 * 5 * 6 * 2, dtype=np.float32).reshape(4, 5, 6, 2)
        img = ants.from_numpy(data, has_components=True)
        nptest.assert_array_equal(img[1:3, 1:4, :].numpy(), data[1:3, 1:4, :, :])
        for idx, error, message in (
            (slice(None, None, 2), ValueError, 'Only unit-step slices'),
            (slice(None, 0), ValueError, 'Empty slices'),
            (slice(-1, None), IndexError, 'Negative slice starts'),
        ):
            with self.subTest(idx=idx):
                with self.assertRaisesRegex(error, message):
                    img[idx]

    def test_numpy_backed_slice_assignment_remains_supported(self):
        data = np.zeros((4, 5, 6), dtype=np.float32)
        img = ants.from_numpy(data.copy())
        img[::2, :, :] = 3
        data[::2, :, :] = 3
        img[::-1, :, :] = data.copy()
        data[::-1, :, :] = data.copy()
        img[:0] = 7
        data[:0] = 7
        nptest.assert_array_equal(img.numpy(), data)

    def test_3d(self):
        img = ants.image_read(ants.get_data('mni'))

        img2 = img[:10,:10,:10]
        self.assertEqual(img2.dimension, 3)
        img2 = img[:5,:5,:5]
        self.assertEqual(img2.dimension, 3)
        img2 = img[1:20,1:10,1:15]
        self.assertEqual(img2.dimension, 3)
        img2 = img[:5,:5,:5]
        self.assertEqual(img2.dimension, 3)

        # down to 2d
        img2 = img[10,:,:]
        self.assertEqual(img2.dimension, 2)
        img2 = img[:,10,:]
        self.assertEqual(img2.dimension, 2)
        img2 = img[:,:,10]
        self.assertEqual(img2.dimension, 2)
        img2 = img[10,:20,:20]
        self.assertEqual(img2.dimension, 2)
        img2 = img[:20,10,:]
        self.assertEqual(img2.dimension, 2)
        img2 = img[2:20,3:30,10]
        self.assertEqual(img2.dimension, 2)

        # down to 1d
        arr = img[10,:,10]
        self.assertTrue(isinstance(arr, np.ndarray))
        arr = img[10,:,5]
        self.assertTrue(isinstance(arr, np.ndarray))

        # single value
        arr = img[10,10,10]

    def test_double_indexing(self):
        img = ants.image_read(ants.get_data('mni'))
        img2 = img[20:,:,:]
        self.assertEqual(img2.shape, (162,218,182))

        img3 = img[0,:,:]
        self.assertEqual(img3.shape, (218,182))

    def test_reverse_error(self):
        img = ants.image_read(ants.get_data('mni'))
        with self.assertRaises(Exception):
            img2 = img[20:10,:,:]

    def test_2d_vector(self):
        img = ants.image_read(ants.get_data('r16'))
        img2 = img[:10,:10]

        img_v = ants.merge_channels([img])
        img_v2 = img_v[:10,:10]

        self.assertTrue(ants.allclose(img2, ants.split_channels(img_v2)[0]))

    def test_2d_vector_multi(self):
        img = ants.image_read(ants.get_data('r16'))
        img2 = img[:10,:10]

        img_v = ants.merge_channels([img,img,img])
        img_v2 = img_v[:10,:10]

        self.assertTrue(ants.allclose(img2, ants.split_channels(img_v2)[0]))
        self.assertTrue(ants.allclose(img2, ants.split_channels(img_v2)[1]))
        self.assertTrue(ants.allclose(img2, ants.split_channels(img_v2)[2]))

    def test_setting_3d(self):
        img = ants.image_read(ants.get_data('mni'))
        img2d = img[100,:,:]

        # setting a sub-image with an image
        img2 = img + 10
        img2[100,:,:] = img2d

        self.assertFalse(ants.allclose(img, img2))
        self.assertTrue(ants.allclose(img2d, img2[100,:,:]))

        # setting a sub-image with an array
        img2 = img + 10
        img2[100,:,:] = img2d.numpy()

        self.assertFalse(ants.allclose(img, img2))
        self.assertTrue(ants.allclose(img2d, img2[100,:,:]))

    def test_setting_2d(self):
        img = ants.image_read(ants.get_data('r16'))
        img2d = img[100,:]

        # setting a sub-image with an image
        img2 = img + 10
        img2[100,:] = img2d

        self.assertFalse(ants.allclose(img, img2))
        self.assertTrue(np.allclose(img2d, img2[100,:]))


    def test_setting_2d_sub_image(self):
        img = ants.image_read(ants.get_data('r16'))
        img2d = img[10:30,10:30]

        # setting a sub-image with an image
        img2 = img + 10
        img2[10:30,10:30] = img2d

        self.assertFalse(ants.allclose(img, img2))
        self.assertTrue(ants.allclose(img2d, img2[10:30,10:30]))

        # setting a sub-image with an array
        img2 = img + 10
        img2[10:30,10:30] = img2d.numpy()

        self.assertFalse(ants.allclose(img, img2))
        self.assertTrue(ants.allclose(img2d, img2[10:30,10:30]))

    def test_setting_correctness(self):

        img = ants.image_read(ants.get_data('r16')) * 0
        self.assertEqual(img.sum(), 0)

        img2 = img[10:30,10:30]
        img2 = img2 + 10
        self.assertEqual(img2.mean(), 10)

        img[:20,:20] = img2
        self.assertEqual(img.sum(), img2.sum())
        self.assertEqual(img.numpy()[:20,:20].sum(), img2.sum())
        self.assertNotEqual(img.numpy()[10:30,10:30].sum(), img2.sum())


    def test_slicing_3d(self):
        img = ants.image_read(ants.get_data('mni'))
        img2 = img[:10,:10,:10]
        img3 = img[10:20,10:20,10:20]

        self.assertTrue(ants.allclose(img2, img3))

        img_np = img.numpy()

        self.assertTrue(np.allclose(img2.numpy(), img_np[:10,:10,:10]))
        self.assertTrue(np.allclose(img[20].numpy(), img_np[20]))
        self.assertTrue(np.allclose(img[:,20:40].numpy(), img_np[:,20:40]))
        self.assertTrue(np.allclose(img[:,:,20:-2].numpy(), img_np[:,:,20:-2]))
        self.assertTrue(np.allclose(img[0:-1,].numpy(), img_np[0:-1,]))
        self.assertTrue(np.allclose(img[100,10:100,0:-1].numpy(), img_np[100,10:100,0:-1]))
        self.assertTrue(np.allclose(img[:,10:,30:].numpy(), img_np[:,10:,30:]))
        # if the slice returns 1D, it should be a numpy array already
        self.assertTrue(np.allclose(img[100:-1,30,40], img_np[100:-1,30,40]))

    def test_slicing_2d(self):
        img = ants.image_read(ants.get_data('r16'))

        img2 = img[:10,:10]

        img_np = img.numpy()

        self.assertTrue(np.allclose(img2.numpy(), img_np[:10,:10]))
        self.assertTrue(np.allclose(img[:,20:40].numpy(), img_np[:,20:40]))
        self.assertTrue(np.allclose(img[0:-1,].numpy(), img_np[0:-1,]))
        self.assertTrue(np.allclose(img[50:,10:-3].numpy(), img_np[50:,10:-3]))
        # if the slice returns 1D, it should be a numpy array already
        self.assertTrue(np.allclose(img[20], img_np[20]))
        self.assertTrue(np.allclose(img[100:-1,30], img_np[100:-1,30]))

if __name__ == '__main__':
    run_tests()
