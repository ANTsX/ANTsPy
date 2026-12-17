"""
Test ants.registration module

nptest.assert_allclose
self.assertEqual
self.assertTrue
"""

import importlib
from unittest.mock import patch

import os
import unittest
from common import run_tests
from numpy.linalg import eigh

import math
import numpy as np
import numpy.testing as nptest
import pandas as pd
import tempfile

import ants


class TestRegistrationScheduleArguments(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module('ants.registration.registration')
        self.image = ants.from_numpy(np.ones((8, 8), dtype=np.float32))

    def capture_args(self, transform='Affine', **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.module, 'get_lib_fn', return_value=lambda args: 0) as lookup:
                captured = []

                def native(args):
                    captured.append(args)
                    return 0

                lookup.return_value = native
                ants.registration(self.image, self.image, transform,
                                  outprefix=os.path.join(directory, 'reg'), **kwargs)
                lookup.assert_called_once_with('antsRegistration')
        self.assertEqual(len(captured), 1)
        self.assertTrue(all(isinstance(value, str) for value in captured[0]))
        return captured[0]

    def test_affine_sequence_forms(self):
        for iterations_form in (tuple, list, np.asarray):
            for shrink_form in (tuple, list, np.asarray):
                for smoothing_form in (tuple, list, np.asarray):
                    with self.subTest(iterations=iterations_form, shrink=shrink_form,
                                      smoothing=smoothing_form):
                        iterations = iterations_form([np.int64(10), np.int32(0)])
                        shrink = shrink_form([np.int64(2), np.int32(1)])
                        smoothing = smoothing_form([np.int64(1), np.int32(0)])
                        args = self.capture_args(aff_iterations=iterations,
                                                 aff_shrink_factors=shrink,
                                                 aff_smoothing_sigmas=smoothing)
                        for flag, expected in (('--convergence', '10x0'),
                                               ('--shrink-factors', '2x1'),
                                               ('--smoothing-sigmas', '1x0')):
                            self.assertEqual(args[args.index(flag) + 1], expected)
                        nptest.assert_array_equal(iterations, [10, 0])
                        nptest.assert_array_equal(shrink, [2, 1])
                        nptest.assert_array_equal(smoothing, [1, 0])

    def test_mixed_scalar_and_single_level_sequence_forms(self):
        cases = [(10, [1], (0,)),
                 ([10], np.int64(1), np.array([0])),
                 (np.array([10]), (1,), np.float64(0.5))]
        for iterations, shrink, smoothing in cases:
            with self.subTest(iterations=iterations, shrink=shrink, smoothing=smoothing):
                args = self.capture_args(aff_iterations=iterations, aff_shrink_factors=shrink,
                                         aff_smoothing_sigmas=smoothing)
                self.assertEqual(args[args.index('--convergence') + 1], '10')
                self.assertEqual(args[args.index('--shrink-factors') + 1], '1')
                self.assertEqual(args[args.index('--smoothing-sigmas') + 1],
                                 '0.5' if np.isscalar(smoothing) else '0')

    def test_scalar_and_fractional_mm_smoothing(self):
        for convert in (int, np.int32, np.int64):
            with self.subTest(convert=convert):
                args = self.capture_args(aff_iterations=convert(0), aff_shrink_factors=convert(1),
                                         aff_smoothing_sigmas=convert(0), smoothing_in_mm=True)
                self.assertEqual(args[args.index('--convergence') + 1], '0')
                self.assertEqual(args[args.index('--shrink-factors') + 1], '1')
                self.assertEqual(args[args.index('--smoothing-sigmas') + 1], '0mm')
        for smoothing in (0.5, np.float32(0.5), np.float64(0.5)):
            args = self.capture_args(aff_iterations=0, aff_shrink_factors=1,
                                     aff_smoothing_sigmas=smoothing, smoothing_in_mm=True)
            self.assertEqual(args[args.index('--smoothing-sigmas') + 1], '0.5mm')
        args = self.capture_args(aff_iterations=[10, 0], aff_shrink_factors=(2, 1),
                                 aff_smoothing_sigmas=np.array([1.5, 0.5]), smoothing_in_mm=True)
        self.assertEqual(args[args.index('--smoothing-sigmas') + 1], '1.5x0.5mm')

    def test_restriction_and_deformable_sequence_forms(self):
        for convert in (tuple, list, np.asarray):
            for levels in (1, 3, 11):
                with self.subTest(convert=convert, levels=levels):
                    iterations = convert([np.int64(0)] * levels)
                    restriction = convert([np.float64(1), np.float32(0.25)])
                    args = self.capture_args('SyNOnly', reg_iterations=iterations,
                                             restrict_transformation=restriction)
                    self.assertEqual(args[args.index('-g') + 1], '1.0x0.25')
                    self.assertEqual(args[args.index('--smoothing-sigmas') + 1],
                                     'x'.join(str(i) for i in range(levels - 1, -1, -1)))
                    self.assertEqual(args[args.index('--shrink-factors') + 1],
                                     'x'.join(str(2 ** i) for i in range(levels - 1, -1, -1)))
                    self.assertIn('x'.join(['0'] * levels), args[args.index('--convergence') + 1])
                    nptest.assert_array_equal(iterations, [0] * levels)
                    nptest.assert_array_equal(restriction, [1, 0.25])

    def test_invalid_vectors_fail_before_native_call(self):
        invalid = {
            'aff_iterations': ([], [1.5, 0], [-1, 0], [True, 0], np.array([[1, 0]])),
            'aff_shrink_factors': ([], [0, 1], [1.5, 1], [np.bool_(True), 1]),
            'aff_smoothing_sigmas': ([], [-1, 0], [np.nan, 0], [np.inf, 0], [False, 0]),
            'reg_iterations': ([], [1.5], [-1], [True], np.array([[1, 0]])),
            'restrict_transformation': ([], [np.nan, 1], [-1, 1], [True, False], 1),
        }
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    with patch.object(self.module, 'get_lib_fn') as lookup:
                        with self.assertRaisesRegex(ValueError, name):
                            ants.registration(self.image, self.image, **{name: value})
                        lookup.assert_not_called()
        for kwargs in (
            dict(aff_iterations=[10, 0], aff_shrink_factors=[1], aff_smoothing_sigmas=[1, 0]),
            dict(aff_iterations=[10, 0], aff_shrink_factors=[2, 1], aff_smoothing_sigmas=[0]),
            dict(aff_iterations=10, aff_shrink_factors=(2, 1), aff_smoothing_sigmas=[1, 0]),
        ):
            with self.subTest(kwargs=kwargs), patch.object(self.module, 'get_lib_fn') as lookup:
                with self.assertRaises(ValueError):
                    ants.registration(self.image, self.image, **kwargs)
                lookup.assert_not_called()


class TestModule_affine_initializer(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        # test ANTsPy/ANTsR example
        fi = ants.image_read(ants.get_ants_data("r16"))
        mi = ants.image_read(ants.get_ants_data("r27"))
        txfile = ants.affine_initializer(fi, mi)
        tx = ants.read_transform(txfile)


class TestModule_apply_transforms(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        # test ANTsPy/ANTsR example
        fixed = ants.image_read(ants.get_ants_data("r16"))
        moving = ants.image_read(ants.get_ants_data("r64"))
        fixed = ants.resample_image(fixed, (64, 64), 1, 0)
        moving = ants.resample_image(moving, (128, 128), 1, 0)
        mytx = ants.registration(fixed=fixed, moving=moving, type_of_transform="SyN")
        mywarpedimage = ants.apply_transforms(
            fixed=fixed, moving=moving, transformlist=mytx["fwdtransforms"]
        )
        self.assertEqual(mywarpedimage.pixeltype, moving.pixeltype)
        self.assertTrue(ants.image_physical_space_consistency(fixed, mywarpedimage,
                                                              0.0001, datatype = False))

        # Call with float precision for transforms, but should still return input type
        mywarpedimage2 = ants.apply_transforms(
            fixed=fixed, moving=moving, transformlist=mytx["fwdtransforms"], singleprecision=True
        )
        self.assertEqual(mywarpedimage2.pixeltype, moving.pixeltype)
        self.assertLessEqual(np.sum((mywarpedimage.numpy() - mywarpedimage2.numpy()) ** 2), 0.1)

        # bad interpolator
        with self.assertRaises(Exception):
            mywarpedimage = ants.apply_transforms(
                fixed=fixed,
                moving=moving,
                transformlist=mytx["fwdtransforms"],
                interpolator="unsupported-interp",
            )

        # transform doesnt exist
        with self.assertRaises(Exception):
            mywarpedimage = ants.apply_transforms(
                fixed=fixed,
                moving=moving,
                transformlist=["blah-blah.mat"],
                interpolator="unsupported-interp",
            )

    def test_invert_affine_transform_files(self):
        # an affine can be inverted whether it is stored as .mat, .txt, .tfm or .h5
        fixed = ants.image_read(ants.get_ants_data("r16"))
        moving = ants.image_read(ants.get_ants_data("r64"))
        tx = ants.create_ants_transform(dimension=2, matrix=[[1.05, 0.1], [0.0, 0.95]],
                                        translation=(3.0, -2.0), center=(128.0, 128.0))
        pts = pd.DataFrame({"x": [10.0, 100.0, 200.0], "y": [20.0, 128.0, 50.0]})
        with tempfile.TemporaryDirectory() as tmpdir:
            inverse_fn = os.path.join(tmpdir, "inverse.mat")
            ants.write_transform(tx.invert(), inverse_fn)
            expected_image = ants.apply_transforms(fixed, moving, [inverse_fn]).numpy()
            expected_points = ants.apply_transforms_to_points(2, pts, [inverse_fn])[["x", "y"]].values
            results = {}
            for ext in (".mat", ".txt", ".tfm", ".h5"):
                fn = os.path.join(tmpdir, "affine" + ext)
                ants.write_transform(tx, fn)
                image = ants.apply_transforms(fixed, moving, [fn], whichtoinvert=[True]).numpy()
                points = ants.apply_transforms_to_points(2, pts, [fn], whichtoinvert=[True])[["x", "y"]].values
                # tx.invert() is computed in single precision, antsApplyTransforms inverts in double
                nptest.assert_allclose(image, expected_image, atol=1e-2)
                nptest.assert_allclose(points, expected_points, atol=1e-4)
                results[ext] = image, points
            for ext in (".txt", ".tfm", ".h5"):
                nptest.assert_array_equal(results[ext][0], results[".mat"][0])
                nptest.assert_array_equal(results[ext][1], results[".mat"][1])

            # a composite transform with a displacement field cannot be inverted, whatever the extension
            field = ants.from_numpy(np.zeros((256, 256, 2), dtype="float32"), has_components=True)
            composite = ants.compose_ants_transforms([tx, ants.transform_from_displacement_field(field)])
            composite_fn = os.path.join(tmpdir, "composite.txt")
            ants.write_transform(composite, composite_fn)
            with self.assertRaises(ValueError):
                ants.apply_transforms(fixed, moving, [composite_fn], whichtoinvert=[True])
            with self.assertRaises(ValueError):
                ants.apply_transforms_to_points(2, pts, [composite_fn], whichtoinvert=[True])


class TestModule_create_jacobian_determinant_image(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        fi = ants.image_read(ants.get_ants_data("r16"))
        mi = ants.image_read(ants.get_ants_data("r64"))
        fi = ants.resample_image(fi, (128, 128), 1, 0)
        mi = ants.resample_image(mi, (128, 128), 1, 0)
        mytx = ants.registration(fixed=fi, moving=mi, type_of_transform=("SyN"))
        try:
            jac = ants.create_jacobian_determinant_image(
                fi, mytx["fwdtransforms"][0], 1
            )
        except:
            pass


class TestModule_create_warped_grid(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        fi = ants.image_read(ants.get_ants_data("r16"))
        mi = ants.image_read(ants.get_ants_data("r64"))
        mygr = ants.create_warped_grid(mi)

        mytx = ants.registration(fixed=fi, moving=mi, type_of_transform=("SyN"))
        mywarpedgrid = ants.create_warped_grid(
            mi,
            grid_directions=(False, True),
            transform=mytx["fwdtransforms"],
            fixed_reference_image=fi,
        )


class TestModule_fsl2antstransform(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        fslmat = np.zeros((4, 4))
        np.fill_diagonal(fslmat, 1)
        img = ants.image_read(ants.get_ants_data("ch2"))
        tx = ants.fsl2antstransform(fslmat, img, img)


class TestModule_interface(unittest.TestCase):
    def setUp(self):
        self.transform_types = (
            "SyNBold",
            "SyNBoldAff",
            "ElasticSyN",
            "SyN",
            "SyNRA",
            "SyNOnly",
            "SyNAggro",
            "SyNCC",
            "TRSAA",
            "SyNabp",
            "SyNLessAggro",
            "TVMSQ",
            "TVMSQC",
            "Rigid",
            "Similarity",
            "Translation",
            "Affine",
            "AffineFast",
            "BOLDAffine",
            "QuickRigid",
            "DenseRigid",
            "BOLDRigid",
            "antsRegistrationSyNQuick[b,32,26]",
            "antsRegistrationSyNQuick[s]",
            "antsRegistrationSyNRepro[s]",
            "antsRegistrationSyN[s]"
        )

    def tearDown(self):
        pass

    def test_example(self):
        fi = ants.image_read(ants.get_ants_data("r16"))
        mi = ants.image_read(ants.get_ants_data("r64"))
        fi = ants.resample_image(fi, (60, 60), 1, 0)
        mi = ants.resample_image(mi, (60, 60), 1, 0)
        mytx = ants.registration(fixed=fi, moving=mi, type_of_transform="SyN")

    def test_affine_interface(self):
        print("Starting affine interface registration test")
        fi = ants.image_read(ants.get_ants_data("r16"))
        mi = ants.image_read(ants.get_ants_data("r64"))
        with self.assertRaises(ValueError):
            ants.registration(
                fixed=fi,
                moving=mi,
                type_of_transform="Translation",
                aff_iterations=4,
                aff_shrink_factors=4,
                aff_smoothing_sigmas=(4, 4),
            )

        mytx = ants.registration(
            fixed=fi,
            moving=mi,
            type_of_transform="Affine",
            aff_iterations=(4, 4),
            aff_shrink_factors=(4, 4),
            aff_smoothing_sigmas=(4, 4),
        )
        mytx = ants.registration(
            fixed=fi,
            moving=mi,
            type_of_transform="Translation",
            aff_iterations=4,
            aff_shrink_factors=4,
            aff_smoothing_sigmas=4,
        )

    def test_registration_types(self):
        print("Starting long registration interface test")
        fi = ants.image_read(ants.get_ants_data("r16"))
        mi = ants.image_read(ants.get_ants_data("r64"))
        fi = ants.resample_image(fi, (60, 60), 1, 0)
        mi = ants.resample_image(mi, (60, 60), 1, 0)

        for ttype in self.transform_types:
            print(f"Testing transform type {ttype}")
            mytx = ants.registration(fixed=fi, moving=mi, type_of_transform=ttype)

            # with mask
            fimask = fi > fi.mean()
            mytx = ants.registration(
                fixed=fi, moving=mi, mask=fimask, type_of_transform=ttype
            )
        print("Finished long registration interface test")

    def test_reg_precision_option(self):
        # Check that registration works with float and double precision
        fi = ants.image_read(ants.get_ants_data("r16"))
        mi = ants.image_read(ants.get_ants_data("r64"))
        fi = ants.resample_image(fi, (60, 60), 1, 0)
        mi = ants.resample_image(mi, (60, 60), 1, 0)
        mytx = ants.registration(fixed=fi, moving=mi, type_of_transform="SyN") # should be float precision
        info = ants.image_header_info(mytx["fwdtransforms"][0])
        self.assertEqual(info['pixeltype'], 'float')
        mytx = ants.registration(fixed=fi, moving=mi, type_of_transform="SyN", singleprecision=False)
        info = ants.image_header_info(mytx["fwdtransforms"][0])
        self.assertEqual(info['pixeltype'], 'double')


class TestModule_metrics(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        fi = ants.image_read(ants.get_ants_data("r16")).clone("float")
        mi = ants.image_read(ants.get_ants_data("r64")).clone("float")
        mival = ants.image_mutual_information(fi, mi)  # -0.1796141


class TestModule_reflect_image(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        fi = ants.image_read(ants.get_ants_data("r16"))
        axis = 2
        asym = ants.reflect_image(fi, axis, "Affine")["warpedmovout"]
        asym = asym - fi


class TestModule_reorient_image(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_reorient_image(self):
        mni = ants.image_read(ants.get_data('mni'))
        mni2 = mni.reorient_image2()

    def test_reorient_image_orientation_codes(self):
        # unrecognised codes used to give RIP without an error
        img = ants.resample_image(ants.image_read(ants.get_data('mni')), (4, 4, 4), use_voxels=False, interp_type=1)
        for orientation in ants.get_possible_orientations():
            with self.subTest(orientation=orientation):
                reoriented = img.reorient_image2(orientation)
                self.assertEqual(ants.get_orientation(reoriented), orientation)
                lower = img.reorient_image2(orientation.lower())
                nptest.assert_array_equal(lower.numpy(), reoriented.numpy())
                nptest.assert_array_equal(lower.direction, reoriented.direction)
        for orientation in ['XYZ', 'RA', 'RRR', '', None]:
            with self.subTest(orientation=orientation):
                with self.assertRaises(ValueError):
                    img.reorient_image2(orientation)
        self.assertEqual(ants.get_orientation(ants.image_read(ants.get_data('mni'), reorient='lpi')), 'LPI')

    def test_get_center_of_mass(self):
        fi = ants.image_read(ants.get_ants_data("r16"))
        com = ants.get_center_of_mass(fi)

        self.assertEqual(len(com), fi.dimension)

        fi = ants.image_read(ants.get_ants_data("r64"))
        com = ants.get_center_of_mass(fi)
        self.assertEqual(len(com), fi.dimension)

        fi = fi.clone("unsigned int")
        com = ants.get_center_of_mass(fi)
        self.assertEqual(len(com), fi.dimension)

        # 3d
        img = ants.image_read(ants.get_ants_data("mni"))
        com = ants.get_center_of_mass(img)
        self.assertEqual(len(com), img.dimension)


class TestModule_resample_image(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_resample_image_example(self):
        fi = ants.image_read(ants.get_ants_data("r16"))
        finn = ants.resample_image(fi, (50, 60), True, 0)
        filin = ants.resample_image(fi, (1.5, 1.5), False, 1)

    def test_resample_channels(self):
        img = ants.image_read( ants.get_ants_data("r16"))
        img = ants.merge_channels([img, img])
        outimg = ants.resample_image(img, (128,128), True)
        self.assertEqual(outimg.shape, (128, 128))
        self.assertEqual(outimg.components, 2)

    def test_resample_image_to_target_example(self):
        fi = ants.image_read(ants.get_ants_data("r16"))
        fi2mm = ants.resample_image(fi, (2, 2), use_voxels=0, interp_type=1)
        resampled = ants.resample_image_to_target(fi2mm, fi, verbose=True)
        self.assertTrue(ants.image_physical_space_consistency(fi, resampled, 0.0001, datatype=True))

    def test_resample_image_to_target_pixeltypes(self):
        # antsApplyTransforms writes a float image, so the result must not depend on the input pixel type
        fi = ants.image_read(ants.get_ants_data("r16"))
        fi2mm = ants.resample_image(fi, (2, 2), use_voxels=0, interp_type=1)
        mask = fi > fi.mean()
        self.assertEqual(mask.pixeltype, "unsigned char")
        # the 2 mm voxel centres fall on every second 1 mm voxel centre
        expected = mask.numpy()[::2, ::2]
        for pixeltype in ("unsigned char", "unsigned int", "float", "double"):
            for interp_type in ("nearestNeighbor", "genericLabel"):
                with self.subTest(pixeltype=pixeltype, interp_type=interp_type):
                    resampled = ants.resample_image_to_target(mask.clone(pixeltype), fi2mm, interp_type=interp_type)
                    self.assertEqual(resampled.pixeltype, fi2mm.pixeltype)
                    nptest.assert_array_equal(resampled.numpy(), expected)


class TestModule_symmetrize_image(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        simage = ants.symmetrize_image(image)


class TestModule_build_template(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        image2 = ants.image_read(ants.get_ants_data("r27"))
        timage = ants.build_template(image_list=(image, image2))

    def test_type_of_transform(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        image2 = ants.image_read(ants.get_ants_data("r27"))
        timage = ants.build_template(image_list=(image, image2))
        timage = ants.build_template(
            image_list=(image, image2), type_of_transform="SyNCC"
        )


class TestModule_multivar(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        image = ants.image_read(ants.get_ants_data("r16"))
        image2 = ants.image_read(ants.get_ants_data("r27"))
        image = ants.resample_image(image, (64, 64), 1, 0)
        image2 = ants.resample_image(image2, (64, 64), 1, 0)
        metrics = [
            ["demons", image, image2, 1, 1],
            ["CC", image, image2, 2, 1],
        ]
        for transform in ("SyNOnly", "antsRegistrationSyNQuick[so]"):
            for singleprecision in (True, False):
                with self.subTest(transform=transform, singleprecision=singleprecision):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        result = ants.registration(
                            image, image2, transform,
                            multivariate_extras=metrics,
                            singleprecision=singleprecision,
                            outprefix=os.path.join(tmpdir, "registration_"),
                            verbose=True,
                        )
                        for key in ("warpedmovout", "warpedfixout"):
                            self.assertTrue(np.isfinite(result[key].numpy()).all())

class TestModule_random(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_landmark_transforms(self):
        fixed = np.array([[50.0,50.0],[200.0,50.0],[200.0,200.0]])
        moving = np.array([[50.0,50.0],[50.0,200.0],[200.0,200.0]])
        xfrm = ants.fit_transform_to_paired_points(moving, fixed, transform_type="syn",
                                            domain_image=ants.image_read(ants.get_data('r16')),
                                            verbose=True)
        xfrm = ants.fit_transform_to_paired_points(moving, fixed, transform_type="tv",
                                            domain_image=ants.image_read(ants.get_data('r16')))
        xfrm = ants.fit_transform_to_paired_points(moving, fixed, transform_type="affine")
        xfrm = ants.fit_transform_to_paired_points(moving, fixed, transform_type="rigid")
        xfrm = ants.fit_transform_to_paired_points(moving, fixed, transform_type="similarity")
        domain_image = ants.image_read(ants.get_ants_data("r16"))
        xfrm = ants.fit_transform_to_paired_points(moving, fixed, transform_type="bspline", domain_image=domain_image, number_of_fitting_levels=5)
        xfrm = ants.fit_transform_to_paired_points(moving, fixed, transform_type="diffeo", domain_image=domain_image, number_of_fitting_levels=6)

        res = ants.fit_time_varying_transform_to_point_sets([fixed, moving, moving],
                                                            domain_image=ants.image_read(ants.get_data('r16')),
                                                            verbose=True)
        # The last two point sets coincide, so some updates are zero; they must
        # not be normalized into NaN.
        self.assertTrue(np.isfinite(res['velocity_field'].numpy()).all())

    def test_deformation_gradient(self):
        fi = ants.image_read( ants.get_ants_data('r16'))
        mi = ants.image_read( ants.get_ants_data('r64'))
        fi = ants.resample_image(fi,(128,128),1,0)
        mi = ants.resample_image(mi,(128,128),1,0)
        mytx = ants.registration(fixed=fi , moving=mi, type_of_transform = ('SyN') )

        dg = ants.deformation_gradient( ants.image_read( mytx['fwdtransforms'][0] ) )
        # Expect some differences between these two methods
        dg_py = ants.deformation_gradient( ants.image_read( mytx['fwdtransforms'][0] ),
                                       py_based=True)

        rot = ants.deformation_gradient( ants.image_read( mytx['fwdtransforms'][0] ),
                                       to_rotation=True)
        rot_py = ants.deformation_gradient( ants.image_read( mytx['fwdtransforms'][0] ),
                                       to_rotation=True, py_based=True)

        def rotation_angle_diff_field(rot_1, rot_2, degrees=False):
            """
            Compute angular difference between two rotation matrix images.
            Inputs:
                rot_1: antsImage with dim*dim components representing the matrix
                rot_2: antsImage with same shape and dimension as rot_1
            Returns:
                angle_diff: numpy array with angle in radians (or degrees if degrees=True)
            """
            # cast and reshape
            dim = rot_1.dimension
            if rot_2.dimension != dim:
                raise ValueError("Rotation images must have the same dimension.")
            if rot_1.shape != rot_2.shape:
                raise ValueError("Rotation images must have the same shape.")
            rot_py1 = rot_1.numpy().reshape(rot_1.shape + (dim, dim))
            rot_py2 = rot_2.numpy().reshape(rot_2.shape + (dim, dim))
            # Compute relative rotation: R_rel = R_py @ R.T
            R_rel = rot_py1 @ np.swapaxes(rot_py2, -2, -1)
            trace = np.trace(R_rel, axis1=-2, axis2=-1)
            if dim == 2:
                angle = np.arccos(np.clip((trace) / 2, -1.0, 1.0))
            elif dim == 3:
                angle = np.arccos(np.clip((trace - 1) / 2, -1.0, 1.0))
            else:
                raise ValueError("Only 2D or 3D rotation matrices are supported.")

            return np.degrees(angle) if degrees else angle

        rot_angle_diff = rotation_angle_diff_field(rot_py, rot, degrees=True)
        self.assertTrue(np.all(rot_angle_diff < 1.5))

        rot_inv = ants.deformation_gradient( ants.image_read( mytx['fwdtransforms'][0] ),
                                       to_inverse_rotation=True)
        rot_py_inv = ants.deformation_gradient( ants.image_read( mytx['fwdtransforms'][0] ),
                                       to_inverse_rotation=True, py_based=True)

        rot_angle_diff = rotation_angle_diff_field(rot_inv, rot_py_inv, degrees=True)
        self.assertTrue(np.all(rot_angle_diff < 1.5))

        # Check it's actually the inverse
        self.assertTrue(np.allclose (rot_py.numpy(), rot_py_inv.numpy()[..., [0, 2, 1, 3]]))

    def test_jacobian(self):
        fi = ants.image_read( ants.get_ants_data('r16'))
        mi = ants.image_read( ants.get_ants_data('r64'))
        fi = ants.resample_image(fi,(128,128),1,0)
        mi = ants.resample_image(mi,(128,128),1,0)
        mytx = ants.registration(fixed=fi , moving=mi, type_of_transform = ('SyN') )
        jac = ants.create_jacobian_determinant_image(fi,mytx['fwdtransforms'][0],1)

    def test_apply_transforms(self):
        fixed = ants.image_read( ants.get_ants_data('r16') )
        moving = ants.image_read( ants.get_ants_data('r64') )
        fixed = ants.resample_image(fixed, (64,64), 1, 0)
        moving = ants.resample_image(moving, (64,64), 1, 0)
        mytx = ants.registration(fixed=fixed , moving=moving ,
                                type_of_transform = 'SyN' )
        mywarpedimage = ants.apply_transforms( fixed=fixed, moving=moving,
                                            transformlist=mytx['fwdtransforms'] )

    def test_apply_transforms_to_points(self):
        fixed = ants.image_read( ants.get_ants_data('r16') )
        moving = ants.image_read( ants.get_ants_data('r27') )
        reg = ants.registration( fixed, moving, 'Affine' )
        d = {'x': [128, 127], 'y': [101, 111]}
        pts = pd.DataFrame(data=d)
        ptsw = ants.apply_transforms_to_points( 2, pts, reg['fwdtransforms'])

    def test_warped_grid(self):
        fi = ants.image_read( ants.get_ants_data( 'r16' ) )
        mi = ants.image_read( ants.get_ants_data( 'r64' ) )
        mygr = ants.create_warped_grid( mi )
        mytx = ants.registration(fixed=fi, moving=mi, type_of_transform = ('SyN') )
        mywarpedgrid = ants.create_warped_grid( mi, grid_directions=(False,True),
                            transform=mytx['fwdtransforms'], fixed_reference_image=fi )

    def test_more_registration(self):
        fi = ants.image_read(ants.get_ants_data('r16'))
        mi = ants.image_read(ants.get_ants_data('r64'))
        fi = ants.resample_image(fi, (60,60), 1, 0)
        mi = ants.resample_image(mi, (60,60), 1, 0)
        mytx = ants.registration(fixed=fi, moving=mi, type_of_transform = 'SyN' )
        mytx = ants.registration(fixed=fi, moving=mi, type_of_transform = 'antsRegistrationSyN[t]' )
        mytx = ants.registration(fixed=fi, moving=mi, type_of_transform = 'antsRegistrationSyN[b]' )
        mytx = ants.registration(fixed=fi, moving=mi, type_of_transform = 'antsRegistrationSyN[s]' )

    def test_motion_correction(self):
        fi = ants.image_read(ants.get_ants_data('ch2'))
        mytx = ants.motion_correction( fi )

    def test_label_image_registration(self):
        fi = ants.image_read(ants.get_ants_data('r16'))
        mi = ants.image_read(ants.get_ants_data('r64'))
        fi = ants.resample_image(fi, (60,60), 1, 0)
        mi = ants.resample_image(mi, (60,60), 1, 0)
        fi_seg = ants.threshold_image(fi, "Kmeans", 3)-1
        mi_seg = ants.threshold_image(mi, "Kmeans", 3)-1
        mytx = ants.label_image_registration([fi_seg],
                                             [mi_seg],
                                             fixed_intensity_images=fi,
                                             moving_intensity_images=mi)

    def test_label_image_registration_without_initial_transforms(self):
        # no initial transform, as for 'identity': the label images still drive the deformable stage
        fi = ants.resample_image(ants.image_read(ants.get_ants_data('r16')), (60, 60), 1, 0)
        mi = ants.resample_image(ants.image_read(ants.get_ants_data('r64')), (60, 60), 1, 0)
        fi_seg = ants.threshold_image(fi, "Kmeans", 3) - 1
        mi_seg = ants.threshold_image(mi, "Kmeans", 3) - 1
        module = importlib.import_module('ants.registration.registration')
        def label_metrics(initial_transforms):
            calls = []
            def capture(args):
                calls.extend(args)
                raise RuntimeError('captured')
            with patch.object(module, 'get_lib_fn', return_value=capture):
                with self.assertRaisesRegex(RuntimeError, 'captured'):
                    ants.label_image_registration([fi_seg], [mi_seg], fixed_intensity_images=fi,
                                                  moving_intensity_images=mi, initial_transforms=initial_transforms)
            return [a for a in calls if a.startswith('MSQ[')]
        xfrm_file = os.path.join(tempfile.mkdtemp(), 'identity.mat')
        ants.write_transform(ants.create_ants_transform(dimension=2), xfrm_file)
        n = len(label_metrics('identity'))
        self.assertGreater(n, 0)
        self.assertEqual(len(label_metrics(None)), n)
        self.assertEqual(len(label_metrics([xfrm_file])), n)
        # without intensity images, the label metrics are the only ones
        reg = ants.label_image_registration([fi_seg], [mi_seg], initial_transforms=None)
        self.assertEqual(len(reg['fwdtransforms']), 1)
        self.assertTrue(os.path.exists(reg['fwdtransforms'][0]))


    def test_tensor_reorient(self):
        fa = 0.75
        trace = 2.1E-3
        l_1 = trace * (1 + (2 * fa) / np.sqrt(3 - 2 * fa**2))
        l_2 = (trace - l_1) / 2

        tensor = np.zeros((3, 3))
        tensor[0, 0] = l_1
        tensor[1, 1] = l_2
        tensor[2, 2] = l_2

        img_shape = (10,10,10)

        # Fill image with this tensor (SymmetricSecondRankTensor has 6 unique values)
        image_data = np.zeros(img_shape + (6,), dtype=np.float32)
        image_data[..., 0] = tensor[0, 0]  # xx
        image_data[..., 1] = tensor[0, 1]  # xy
        image_data[..., 2] = tensor[0, 2]  # xz
        image_data[..., 3] = tensor[1, 1]  # yy
        image_data[..., 4] = tensor[1, 2]  # yz
        image_data[..., 5] = tensor[2, 2]  # zz

        tensor_image = ants.from_numpy(image_data, has_components=True)
        tensor_image.set_direction(np.eye(3))
        tensor_image.set_spacing((1.0, 1.0, 1.0))
        tensor_image.set_origin((0.0, 0.0, 0.0))

        ref_image = ants.from_numpy(image_data[..., 0], has_components=False)
        ants.copy_image_info(tensor_image, ref_image)

        theta = math.radians(20)
        tx_params = np.array([math.cos(theta), -math.sin(theta), 0, math.sin(theta), math.cos(theta), 0, 0, 0, 1, 0, 0, 0])

        affine_tx = ants.create_ants_transform(transform_type="AffineTransform", dimension=3, parameters=tx_params)

        fd, tx_fn = tempfile.mkstemp(suffix=".mat")
        os.close(fd)

        ants.write_transform(affine_tx, tx_fn)

        reoriented_tensor = ants.apply_transforms(ref_image, tensor_image, tx_fn, imagetype=2, verbose=True).numpy()

        os.remove(tx_fn)

        mid = reoriented_tensor.shape[0] // 2

        dtUpper = reoriented_tensor[mid, mid, mid]

        # Convert upper-triangular to full tensor
        T = np.array([
            [dtUpper[0], dtUpper[1], dtUpper[2]],
            [dtUpper[1], dtUpper[3], dtUpper[4]],
            [dtUpper[2], dtUpper[4], dtUpper[5]],
        ])

        # Check tensor has been reoriented by theta
        # Compute eigenvectors and eigenvalues
        eigvals, eigvecs = eigh(T)
        principal_ev = eigvecs[:, np.argmax(eigvals)]

        # The expected reorientation is the opposite to the forward transform
        expected_ev = np.array([math.cos(-theta), math.sin(-theta), 0])

        dot = np.abs(np.dot(principal_ev, expected_ev))
        assert math.isclose(dot, 1.0, abs_tol=1e-3), f"Principal eigenvector {principal_ev}, expected {expected_ev}"

    def test_vector_reorient(self):

        vector = np.zeros(3)
        vector[0] = 1.0
        vector[1] = 0.0
        vector[2] = 0.0

        img_shape = (10,10,10)

        # Fill image with this vector (SymmetricSecondRankTensor has 6 unique values)
        image_data = np.zeros(img_shape + (3,), dtype=np.float32)
        image_data[..., 0] = vector[0]
        image_data[..., 1] = vector[1]
        image_data[..., 2] = vector[2]

        vector_image = ants.from_numpy(image_data, has_components=True)
        vector_image.set_direction(np.eye(3))
        vector_image.set_spacing((1.0, 1.0, 1.0))
        vector_image.set_origin((0.0, 0.0, 0.0))

        ref_image = ants.from_numpy(image_data[..., 0], has_components=False)
        ants.copy_image_info(vector_image, ref_image)

        theta = math.radians(20)
        tx_params = np.array([math.cos(theta), -math.sin(theta), 0, math.sin(theta), math.cos(theta), 0, 0, 0, 1, 0, 0, 0])

        affine_tx = ants.create_ants_transform(transform_type="AffineTransform", dimension=3, parameters=tx_params)

        fd, tx_fn = tempfile.mkstemp(suffix=".mat")
        os.close(fd)

        ants.write_transform(affine_tx, tx_fn)

        reoriented_vector = ants.apply_transforms(ref_image, vector_image, tx_fn, imagetype=1, verbose=True).numpy()

        os.remove(tx_fn)

        mid = reoriented_vector.shape[0] // 2

        vecR = reoriented_vector[mid, mid, mid]

        # The expected reorientation is the opposite to the forward transform
        expected_vec = np.array([math.cos(-theta), math.sin(-theta), 0])

        dot = np.abs(np.dot(vecR, expected_vec))
        assert math.isclose(dot, 1.0, abs_tol=1e-3), f"Vector {vecR}, expected {expected_vec}"




class TestSyNMetricParameters(unittest.TestCase):
    def test_syn_presets_honor_explicit_metric_parameters(self):
        module = importlib.import_module('ants.registration.registration')
        image = ants.from_numpy(np.ones((8, 8), dtype='float32'))
        for transform, radius in [('antsRegistrationSyNQuickRepro[so]', '2'), ('antsRegistrationSyNQuickRepro[so,5]', '5'), ('antsRegistrationSyN[so,4]', '4'), ('antsRegistrationSyNQuick[so,17]', '17')]:
            calls = []
            def capture(args):
                calls.extend(args)
                raise RuntimeError('captured')
            with patch.object(module, 'get_lib_fn', return_value=capture):
                with self.assertRaisesRegex(RuntimeError, 'captured'):
                    ants.registration(image, image, type_of_transform=transform)
            metric = next(a for a in calls if a.startswith(('CC[', 'MI[')))
            self.assertTrue(metric.endswith(',' + radius + ']'), metric)

    def test_registration_reads_current_deterministic_setting(self):
        image = ants.from_numpy(np.ones((8, 8), dtype='float32'))
        previous_threads = os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS")
        previous = (ants.config._deterministic, ants.config._random_seed)
        try:
            ants.config.set_ants_deterministic(True)
            with self.assertRaisesRegex(ValueError, 'not deterministic'):
                ants.registration(image, image, type_of_transform='Rigid')
        finally:
            ants.config._deterministic, ants.config._random_seed = previous
            if previous_threads is None:
                os.environ.pop("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", None)
            else:
                os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = previous_threads

if __name__ == "__main__":
    run_tests()
