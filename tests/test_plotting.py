"""
Test ants.learn module

nptest.assert_allclose
self.assertEqual
self.assertTrue
"""

import os
import unittest
import warnings
from unittest.mock import patch
import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
from common import run_tests
from tempfile import mktemp, TemporaryDirectory
from unittest.mock import patch

# Prevent displaying figures
import matplotlib as mpl
backend_ =  mpl.get_backend() 
mpl.use("Agg")  

import numpy as np
import numpy.testing as nptest

import ants
import matplotlib.pyplot as plt


class TestPlotRegressions(unittest.TestCase):

    def setUp(self):
        self.warning_filters = warnings.filters[:]
        self.show = patch.object(plt, "show")
        self.show.start()

    def tearDown(self):
        self.show.stop()
        plt.close("all")
        warnings.filters[:] = self.warning_filters

    @staticmethod
    def displayed_slice(data, axis, index):
        plane = np.take(data, index, axis=axis)
        return plane.T[::-1] if axis != 2 else plane.T

    def test_automatic_slices_use_nonzero_voxels(self):
        for axis in range(3):
            for values in ([-1, -2], [1, -1], [1e-6, -1e-6]):
                for reverse in (False, True):
                    with self.subTest(axis=axis, values=values, reverse=reverse):
                        data = np.zeros((6, 8, 10), dtype=np.float32)
                        rolled = np.moveaxis(data, axis, 0)
                        rolled[1, 0, :2] = values
                        rolled[-2, 0, :2] = values
                        ants.plot(ants.from_numpy(data), axis=axis, nslices=2,
                                  slice_buffer=0, reverse=reverse,
                                  reorient=False, resample=False)
                        indices = [1, data.shape[axis] - 2]
                        if reverse:
                            indices.reverse()
                        for ax, index in zip(plt.gcf().axes, indices):
                            nptest.assert_array_equal(
                                ax.images[0].get_array(),
                                self.displayed_slice(data, axis, index))
                        self.assertEqual(len(plt.gcf().axes), 2)
                        plt.close("all")

    def test_empty_image_does_not_create_figure(self):
        with self.assertWarnsRegex(UserWarning, "Image must be non-zero"):
            ants.plot(ants.from_numpy(np.zeros((6, 8, 10), dtype=np.float32)))
        self.assertEqual(plt.get_fignums(), [])

    def test_relative_slices_include_endpoints(self):
        for shape in ((6, 8, 10), (1, 1, 1)):
            data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1
            for axis in range(3):
                for slices in ([0., .5, 1.], (0., .5, 1.),
                               np.array([0., .5, 1.]), 1., np.float64(1.)):
                    with self.subTest(shape=shape, axis=axis, slices=slices):
                        ants.plot(ants.from_numpy(data), slices=slices, axis=axis,
                                  reorient=False, resample=False)
                        fractions = np.atleast_1d(slices)
                        self.assertEqual(len(plt.gcf().axes), len(fractions))
                        for ax, fraction in zip(plt.gcf().axes, fractions):
                            index = int(fraction * (shape[axis] - 1))
                            nptest.assert_array_equal(
                                ax.images[0].get_array(),
                                self.displayed_slice(data, axis, index))
                        plt.close("all")

    def test_absolute_slices_keep_their_indices(self):
        data = np.arange(480, dtype=np.float32).reshape(6, 8, 10) + 1
        ants.plot(ants.from_numpy(data), slices=[0, 2, 5],
                  reorient=False, resample=False)
        for ax, index in zip(plt.gcf().axes, [0, 2, 5]):
            nptest.assert_array_equal(ax.images[0].get_array(),
                                     self.displayed_slice(data, 0, index))

    def test_overlay_alignment_uses_shape_and_geometry(self):
        def render(kind, img, overlay):
            if kind == "plot":
                ants.plot(img, overlay, slices=[.5], reorient=False, resample=False)
            elif kind == "plot_ortho":
                ants.plot_ortho(img, overlay, reorient=False, xyz_lines=False)
            else:
                ants.plot_ortho_stack([img], [overlay], reorient=False)
            arrays = [artist.get_array().copy() for ax in plt.gcf().axes
                      for artist in ax.images]
            plt.close("all")
            return arrays

        img = ants.from_numpy(np.ones((6, 8, 10), dtype=np.float32))
        for kind in ("plot", "plot_ortho", "plot_ortho_stack"):
            for mismatch in ("none", "smaller", "larger", "equal_sum_shape",
                             "origin", "spacing", "direction"):
                with self.subTest(kind=kind, mismatch=mismatch):
                    shape = {"smaller": (2, 8, 10), "larger": (8, 8, 10),
                             "equal_sum_shape": (4, 10, 10)}.get(mismatch, img.shape)
                    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1
                    overlay = ants.from_numpy(data)
                    if mismatch == "origin":
                        overlay.set_origin((1, 0, 0))
                    elif mismatch == "spacing":
                        overlay.set_spacing((2, 1, 1))
                    elif mismatch == "direction":
                        overlay.set_direction(np.diag([-1., -1., 1.]))
                        overlay.set_origin((5, 7, 0))
                    interp = "nearestNeighbor" if kind == "plot" else "linear"
                    expected_overlay = ants.resample_image_to_target(
                        overlay, img, interp_type=interp)
                    with patch.object(ants, "resample_image_to_target",
                                      wraps=ants.resample_image_to_target) as resample:
                        actual = render(kind, img, overlay)
                    self.assertEqual(resample.call_count, int(mismatch != "none"))
                    if mismatch != "none":
                        resample.assert_called_once_with(overlay, img, interp_type=interp)
                    expected = render(kind, img, expected_overlay)
                    self.assertEqual(len(actual), len(expected))
                    self.assertGreater(len(actual), 0)
                    for actual_array, expected_array in zip(actual, expected):
                        nptest.assert_array_equal(actual_array, expected_array)
                        nptest.assert_array_equal(np.ma.getmaskarray(actual_array),
                                                 np.ma.getmaskarray(expected_array))

    def test_directory_recursion_and_filename_filter(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "child").mkdir()
            for name in ("keep.nii.gz", "skip.nii.gz", "keep.txt", "child/keep.nii.gz"):
                (root / name).touch()
            img = ants.from_numpy(np.ones((3, 3), dtype=np.float32))
            for recursive, count in ((False, 1), (True, 2)):
                with self.subTest(recursive=recursive), \
                        patch.object(ants, "image_read", return_value=img) as read, \
                        patch.object(ants, "plot") as plot:
                    ants.plot_directory(directory, recursive=recursive, regex="keep*",
                                        save_prefix="prefix_", save_suffix="_suffix")
                    self.assertEqual(read.call_count, count)
                    self.assertEqual(plot.call_count, count)
                    for call in plot.call_args_list:
                        self.assertEqual(Path(call.kwargs["filename"]).name,
                                         "prefix_keep_suffix.png")

    def test_histogram_density_counts_and_fitted_curve(self):
        from scipy.stats import norm
        values = np.linspace(-3, 5, 100, dtype=np.float32).reshape(10, 10)
        img = ants.from_numpy(values)
        for normalized in (True, False, 2., 0., np.bool_(True)):
            with self.subTest(normfreq=normalized):
                ants.plot_hist(img, normfreq=normalized, fit_line=True)
                ax = plt.gca()
                bars = ax.patches
                if normalized:
                    area = sum(bar.get_width() * bar.get_height() for bar in bars)
                    self.assertAlmostEqual(area, 1)
                else:
                    self.assertEqual(sum(bar.get_height() for bar in bars), values.size)
                line = ax.lines[0]
                expected = norm.pdf(line.get_xdata(), values.mean(dtype=np.float64),
                                    values.std(dtype=np.float64))
                if not normalized:
                    expected *= values.size * bars[0].get_width()
                nptest.assert_allclose(line.get_ydata(), expected)
                plt.close("all")

    def test_histogram_empty_and_constant_intensities(self):
        img = ants.from_numpy(np.ones((4, 4), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "above threshold"):
            ants.plot_hist(img, threshold=2, fit_line=True)
        with self.assertWarnsRegex(UserWarning, "zero or nonfinite variance"):
            ants.plot_hist(img, fit_line=True)
        self.assertEqual(len(plt.gca().lines), 0)
        self.assertTrue(all(np.isfinite(bar.get_height()) for bar in plt.gca().patches))

    def test_movie_frames_and_callbacks(self):
        module = importlib.import_module("ants.plotting.movie")
        for shape, foreground in (((20, 20, 20), 10), ((20, 20, 20), 19),
                                  ((6, 8, 10), 0), ((6, 8, 10), None)):
            with self.subTest(shape=shape, foreground=foreground):
                data = np.zeros(shape, dtype=np.float32)
                if foreground is not None:
                    data[foreground] = -1
                img = ants.from_numpy(data)
                padded = img.pad_image().numpy()
                with patch.object(module.animation, "FuncAnimation") as animate:
                    ants.movie(img)
                frames = animate.call_args.kwargs["frames"]
                if shape[0] == 20:
                    nptest.assert_array_equal(frames, np.arange(max(0, foreground - 5),
                                                               min(20, foreground + 6)))
                self.assertGreater(len(frames), 0)
                self.assertGreaterEqual(frames.min(), 0)
                self.assertLess(frames.max(), padded.shape[0])
                update = animate.call_args.args[1]
                for frame in frames:
                    artist, = update(frame)
                    nptest.assert_array_equal(artist.get_array(), padded[frame])
                plt.close("all")

    def test_movie_saves_with_requested_writer(self):
        from matplotlib.animation import PillowWriter
        from PIL import Image
        data = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
        with TemporaryDirectory() as directory:
            filename = str(Path(directory) / "movie.gif")
            ants.movie(ants.from_numpy(data), filename=filename, writer=PillowWriter(fps=5))
            with Image.open(filename) as movie:
                self.assertEqual(movie.n_frames, 4)

    def test_stack_transforms_every_image_and_overlay(self):
        data = np.arange(240, dtype=np.float32).reshape(4, 6, 10) + 1
        first = ants.from_numpy(data, spacing=(1, 1, 4))
        second = ants.from_numpy(data * 7, spacing=(1, 1, 4), origin=(.2, 0, 0))
        reference = ants.resample_image_to_target(second, first, interp_type="linear")
        for transpose in (False, True):
            with self.subTest(transpose=transpose):
                images = [first, second]
                overlays = [first.clone(), second.clone()]
                ants.plot_ortho_stack(images, overlays, reorient="LAI", transpose=transpose)
                actual = [artist.get_array().copy() for ax in plt.gcf().axes
                          for artist in ax.images]
                plt.close("all")
                ants.plot_ortho_stack([first, reference], [first.clone(), reference.clone()],
                                      reorient="LAI", transpose=transpose)
                expected = [artist.get_array() for ax in plt.gcf().axes for artist in ax.images]
                self.assertEqual(len(actual), 12)
                for result, target in zip(actual, expected):
                    nptest.assert_array_equal(result, target)
                    nptest.assert_array_equal(np.ma.getmaskarray(result), np.ma.getmaskarray(target))
                self.assertIs(images[0], first)
                self.assertIs(images[1], second)
                self.assertTrue(ants.image_physical_space_consistency(overlays[1], second))
                plt.close("all")

    def test_stack_sparse_overlays_and_per_image_limits(self):
        data = np.arange(216, dtype=np.float32).reshape(6, 6, 6) + 1
        images = [ants.from_numpy(data * factor) for factor in (1, 10, 100)]
        for scale in (False, True, (.2, .8), np.array([.2, .8])):
            for present in ((False, True, False), (True, False, True), (False, False, False)):
                with self.subTest(scale=scale, present=present):
                    overlays = [img if use else None for img, use in zip(images, present)]
                    ants.plot_ortho_stack(images, overlays, reorient=False, scale=scale)
                    for i, img in enumerate(images):
                        limits = img.quantile((.05, .95) if scale is True else scale) \
                            if scale is not False else None
                        for ax in plt.gcf().axes[i * 3:(i + 1) * 3]:
                            plane = ax.images[0].get_array()
                            nptest.assert_allclose(ax.images[0].get_clim(), limits if limits is not None
                                                   else (plane.min(), plane.max()))
                            self.assertEqual(len(ax.images), 1 + present[i])
                            if present[i]:
                                nptest.assert_allclose(ax.images[1].get_clim(), (img.min(), img.max()))
                    plt.close("all")

    def test_orthographic_crosshairs_match_displayed_voxel(self):
        for kind in ("plot_ortho", "plot_ortho_stack"):
            for xyz in ((0, 0, 0), (4, 6, 8), (1, 2, 3)):
                with self.subTest(kind=kind, xyz=xyz):
                    data = np.ones((5, 7, 9), dtype=np.float32)
                    data[xyz] = 100
                    img = ants.from_numpy(data)
                    if kind == "plot_ortho":
                        ants.plot_ortho(img, xyz=xyz, xyz_pad=0, reorient=False, alpha=.3)
                    else:
                        ants.plot_ortho_stack([img], xyz=xyz, xyz_lines=True,
                                              xyz_pad=0, reorient=False, alpha=.3)
                    for ax in plt.gcf().axes[:3]:
                        plane = ax.images[0].get_array()
                        row, col = np.unravel_index(np.argmax(plane), plane.shape)
                        nptest.assert_array_equal(ax.lines[0].get_xdata(), [col, col])
                        nptest.assert_array_equal(ax.lines[1].get_ydata(), [row, row])
                        self.assertEqual(ax.images[0].get_alpha(), .3)
                    plt.close("all")

    def test_ortho_orientation_labels_and_overlay(self):
        data = np.arange(480, dtype=np.float32).reshape(6, 8, 10) + 1
        img = ants.from_numpy(data)
        for orientation, labels in (
                ("RPI", [("S", "I", "A", "P"), ("S", "I", "L", "R"), ("A", "P", "L", "R")]),
                ("LAI", [("S", "I", "P", "A"), ("S", "I", "R", "L"), ("P", "A", "R", "L")])):
            for kind in ("plot_ortho", "plot_ortho_stack"):
                with self.subTest(orientation=orientation, kind=kind):
                    if kind == "plot_ortho":
                        ants.plot_ortho(img, img.clone(), reorient=orientation, xyz_lines=False)
                    else:
                        ants.plot_ortho_stack([img], [img.clone()], reorient=orientation)
                    for ax, panel_labels in zip(plt.gcf().axes[:3], labels):
                        self.assertEqual(tuple(text.get_text() for text in ax.texts), panel_labels)
                        nptest.assert_array_equal(ax.images[0].get_array(), ax.images[1].get_array())
                    plt.close("all")


class TestPlotDirectoryFilenames(unittest.TestCase):

    def test_preserves_directory_stem_prefix_and_suffix(self):
        with TemporaryDirectory(suffix='.png') as directory:
            for dimension in (2, 3):
                image = ants.from_numpy(np.ones((4,) * dimension, dtype=np.float32))
                for stem in ('subject', 'subject.session', 'subject.npy.copy',
                             'subject.png.copy', 'nii.gz'):
                    with self.subTest(dimension=dimension, stem=stem):
                        filename = os.path.join(directory, stem + '.nii.gz')
                        ants.image_write(image, filename)
                        try:
                            with patch.object(ants, 'plot') as plot:
                                ants.plot_directory(directory, regex=stem + '.nii.gz',
                                                    save_prefix='qc.png_',
                                                    save_suffix='.png_review', axis=0)
                            axis_suffix = '_axis0' if dimension == 3 else ''
                            expected = os.path.join(directory, 'qc.png_' + stem +
                                                    '.png_review' + axis_suffix + '.png')
                            plot.assert_called_once()
                            self.assertEqual(plot.call_args.kwargs['filename'], expected)
                        finally:
                            os.remove(filename)


class TestModule_plot(unittest.TestCase):

    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data('r16'))
        img3d = ants.image_read(ants.get_ants_data('mni'))
        self.imgs = [img2d, img3d]

    def tearDown(self):
        pass

    def test_plot_example(self):
        filename = mktemp(suffix='.png')
        for img in self.imgs:
            ants.plot(img)
            ants.plot(img, overlay=img*2)
            ants.plot(img, overlay=img*2)
            ants.plot(img, filename=filename)
    
    def test_extra_plot(self):
        img = ants.image_read(ants.get_ants_data('r16'))
        ants.plot(img, overlay=img*2, domain_image_map=ants.image_read(ants.get_data('r64')))

        img = ants.image_read(ants.get_ants_data('r16'))
        ants.plot(img, crop=True)

        img = ants.image_read(ants.get_ants_data('mni'))
        ants.plot(img, overlay=img*2, 
                  domain_image_map=ants.image_read(ants.get_data('mni')).resample_image((4,4,4)))

        img = ants.image_read(ants.get_ants_data('mni'))
        ants.plot(img, overlay=img*2, reorient=True, crop=True)
        
    def test_random(self):
        img = ants.image_read(ants.get_ants_data('r16'))
        img3 = ants.image_read(ants.get_data('r64'))
        img2 = ants.image_read(ants.get_ants_data('mni'))
        imgv = ants.merge_channels([img2])
        
        ants.plot(img2, axis='x', scale=True, ncol=1)
        ants.plot(img2, axis='y', scale=(0.05, 0.95))
        ants.plot(img2, axis='z', slices=[10,20,30], title='Test', cbar=True,
                  cbar_vertical=True)
        ants.plot(img2, cbar=True, cbar_vertical=False)
        ants.plot(img, black_bg=False, title='Test', cbar=True)
        imgx = img2.clone()
        imgx.set_spacing((10,1,1))
        ants.plot(imgx)
        ants.plot(ants.get_ants_data('r16'), overlay=ants.get_data('r64'), blend=True)
        with self.assertRaises(Exception):
            ants.plot(ants.get_ants_data('r16'), overlay=123)
        with self.assertRaises(Exception):
            ants.plot(ants.get_ants_data('r16'), overlay=ants.merge_channels([img,img]))
        ants.plot(ants.from_numpy(np.zeros((100,100))))
        ants.plot(img.clone('unsigned int'))
        
        ants.plot(img, domain_image_map=img3)
        
        with self.assertRaises(Exception):
            ants.plot(123)
        
        
        
        
        
        
        
class TestModule_plot_ortho(unittest.TestCase):

    def setUp(self):
        img3d = ants.image_read(ants.get_ants_data('mni'))
        self.imgs = [img3d]

    def tearDown(self):
        pass

    def test_plot_example(self):
        filename = mktemp(suffix='.png')
        for img in self.imgs:
            ants.plot_ortho(img)
            ants.plot_ortho(img, filename=filename)
            
    def test_plot_extra(self):
        img = ants.image_read(ants.get_ants_data('mni'))
        ants.plot_ortho(img, overlay=img*2, 
                  domain_image_map=ants.image_read(ants.get_data('mni')))

        img = ants.image_read(ants.get_ants_data('mni'))
        ants.plot_ortho(img, overlay=img*2, reorient=True, crop=True)
        
    def test_random_params(self):
        img = ants.image_read(ants.get_ants_data('mni')).resample_image((4,4,4))
        img2 = ants.image_read(ants.get_data('r16'))
        ants.plot_ortho(ants.get_data('mni'), overlay=ants.get_data('mni'))
        with self.assertRaises(Exception):
            ants.plot_ortho(123)
        with self.assertRaises(Exception):
            ants.plot_ortho(img2)
        with self.assertRaises(Exception):
            ants.plot_ortho(img, overlay=img2)
            
        imgx = img.clone()
        imgx.set_spacing((3,3,3))
        ants.plot_ortho(img,overlay=imgx)
        ants.plot_ortho(img.clone('unsigned int'),overlay=img, blend=True)
        
        imgx = img.clone()
        imgx.set_spacing((10,1,1))
        ants.plot_ortho(imgx)
        
        ants.plot_ortho(img, flat=True, title='Test', text='This is a test')
        ants.plot_ortho(img, title='Test', text='This is a test', cbar=True)
        
        with self.assertRaises(Exception):
            ants.plot_ortho(img, domain_image_map=123)
            
        with self.assertRaises(Exception):
            ants.plot_orto(ants.merge_channels([img,img]))
        

class TestModule_plot_ortho_stack(unittest.TestCase):

    def setUp(self):
        self.img = ants.image_read(ants.get_ants_data('mni'))

    def tearDown(self):
        pass

    def test_plot_example(self):
        filename = mktemp(suffix='.png')
        ants.plot_ortho_stack([self.img, self.img])
        ants.plot_ortho_stack([self.img, self.img], filename=filename)
        
    def test_extra_ortho_stack(self):
        img = ants.image_read(ants.get_ants_data('mni'))
        ants.plot_ortho_stack([img, img], overlays=[img*2, img*2],
                  domain_image_map=ants.image_read(ants.get_data('mni')))

        img = ants.image_read(ants.get_ants_data('mni'))
        ants.plot_ortho_stack([img, img], overlays=[img*2, img*2],  reorient=True, crop=True)

class TestModule_plot_hist(unittest.TestCase):

    def setUp(self):
        img2d = ants.image_read(ants.get_ants_data('r16'))
        img3d = ants.image_read(ants.get_ants_data('mni'))
        self.imgs = [img2d, img3d]

    def tearDown(self):
        pass

    def test_plot_example(self):
        filename = mktemp(suffix='.png')
        for img in self.imgs:
            ants.plot_hist(img)

class TestModule_plot_grid(unittest.TestCase):

    def setUp(self):
        mni1 = ants.image_read(ants.get_data('mni'))
        mni2 = mni1.smooth_image(1.)
        mni3 = mni1.smooth_image(2.)
        mni4 = mni1.smooth_image(3.)
        self.images3d = np.asarray([[mni1, mni2],
                                    [mni3, mni4]])
        self.images2d = np.asarray([[mni1.slice_image(2,100), mni2.slice_image(2,100)],
                                    [mni3.slice_image(2,100), mni4.slice_image(2,100)]])

    def tearDown(self):
        pass

    def test_plot_example(self):
        ants.plot_grid(self.images3d, slices=100)
        # should take middle slices if none are given
        ants.plot_grid(self.images3d)
        # should work with 2d images
        ants.plot_grid(self.images2d)
        
    def test_examples(self):
        mni1 = ants.image_read(ants.get_data('mni'))
        mni2 = mni1.smooth_image(1.)
        mni3 = mni1.smooth_image(2.)
        mni4 = mni1.smooth_image(3.)
        images = np.asarray([[mni1, mni2],
                            [mni3, mni4]])
        slices = np.asarray([[100, 100],
                            [100, 100]])
        ants.plot_grid(images=images, slices=slices, title='2x2 Grid')
        images2d = np.asarray([[mni1.slice_image(2,100), mni2.slice_image(2,100)],
                            [mni3.slice_image(2,100), mni4.slice_image(2,100)]])
        ants.plot_grid(images=images2d, title='2x2 Grid Pre-Sliced')
        ants.plot_grid(images.reshape(1,4), slices.reshape(1,4), title='1x4 Grid')
        ants.plot_grid(images.reshape(4,1), slices.reshape(4,1), title='4x1 Grid')

        # Padding between rows and/or columns
        ants.plot_grid(images, slices, cpad=0.02, title='Col Padding')
        ants.plot_grid(images, slices, rpad=0.02, title='Row Padding')
        ants.plot_grid(images, slices, rpad=0.02, cpad=0.02, title='Row and Col Padding')

        # Adding plain row and/or column labels
        ants.plot_grid(images, slices, title='Adding Row Labels', rlabels=['Row #1', 'Row #2'])
        ants.plot_grid(images, slices, title='Adding Col Labels', clabels=['Col #1', 'Col #2'])
        ants.plot_grid(images, slices, title='Row and Col Labels',
                    rlabels=['Row 1', 'Row 2'], clabels=['Col 1', 'Col 2'])

        # Making a publication-quality image
        images = np.asarray([[mni1, mni2, mni2],
                            [mni3, mni4, mni4]])
        slices = np.asarray([[100, 100, 100],
                            [100, 100, 100]])
        axes = np.asarray([[0, 1, 2],
                        [0, 1, 2]])
        ants.plot_grid(images, slices, axes, title='Publication Figures with ANTsPy',
                    tfontsize=20, title_dy=0.03, title_dx=-0.04,
                    rlabels=['Row 1', 'Row 2'],
                    clabels=['Col 1', 'Col 2', 'Col 3'],
                    rfontsize=16, cfontsize=16)


class TestModule_plot_ortho_stack(unittest.TestCase):

    def setUp(self):
        pass
    def tearDown(self):
        pass
    
    def test_random_ortho_stack_params(self):
        img = ants.image_read(ants.get_data('mni')).resample_image((4,4,4))
        img2 = ants.image_read(ants.get_data('r16')).resample_image((4,4))
        
        ants.plot_ortho_stack([ants.get_data('mni'), ants.get_data('mni')])
        ants.plot_ortho_stack([ants.get_data('mni'), ants.get_data('mni')],
                              overlays=[ants.get_data('mni'), ants.get_data('mni')])
        
        with self.assertRaises(Exception):
            ants.plot_ortho_stack([1,2,3])
        with self.assertRaises(Exception):
            ants.plot_ortho_stack([img2,img2])
        with self.assertRaises(Exception):
            ants.plot_ortho_stack([img,img], overlays=[img2,img2])
        with self.assertRaises(Exception):
            ants.plot_ortho_stack([img,img], overlays=[1,2])
            
        imgx = img.clone()
        imgx.set_spacing((2,2,2))
        ants.plot_ortho_stack([img,imgx])
        
        imgx.set_spacing((2,1,1))
        ants.plot_ortho_stack([imgx,img])
        
        ants.plot_ortho_stack([img,img], scale=True, transpose=True,
                              title='Test', colpad=1, rowpad=1,
                              xyz_lines=True)
        ants.plot_ortho_stack([img,img], scale=(0.05,0.95))
            
if __name__ == '__main__':
    run_tests()
