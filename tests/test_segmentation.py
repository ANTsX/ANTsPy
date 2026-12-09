"""
Test ants.registration module

nptest.assert_allclose
self.assertEqual
self.assertTrue


class TestModule_geo_seg(unittest.TestCase):

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        image = ants.image_read(ants.get_ants_data('simple'))
        image = ants.n3_bias_field_correction(image, 4)
        image = ants.n3_bias_field_correction(image, 2)
        bmk = ants.get_mask(image)
        segs = ants.kmeans_segmentation(image, 3, bmk)
        priors = segs['probabilityimages']
        seg = ants.geo_seg(image, bmk, priors)


"""


import os
import importlib
import unittest
from common import run_tests
from tempfile import mktemp, TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import numpy.testing as nptest

import ants

class TestSegmentationFilenames(unittest.TestCase):

    def test_atropos_prior_preserves_placeholder_in_directory(self):
        module = importlib.import_module('ants.segmentation.atropos')
        image = ants.from_numpy(np.ones((4, 4), dtype=np.float32))
        with TemporaryDirectory(suffix='%02d') as directory:
            template = os.path.join(directory, 'antsrtestprob%02d.nii.gz')
            native = Mock(return_value=0)
            with patch.object(module, 'mktemp', return_value=template), \
                    patch.object(module, 'get_lib_fn', return_value=native):
                result = ants.atropos(image, image, i=[image, image])
            native.assert_called_once()
            for number in (1, 2):
                self.assertTrue(os.path.isfile(os.path.join(
                    directory, 'antsrtestprob%02d.nii.gz' % number)))
            self.assertEqual(len(result['probabilityimages']), 2)

    def test_joint_fusion_preserves_basename_in_directory(self):
        module = importlib.import_module('ants.segmentation.joint_label_fusion')
        image = ants.from_numpy(np.ones((4, 4), dtype=np.float32))
        with TemporaryDirectory() as directory:
            output_directory = os.path.join(directory, 'prob%02d.nii.gz', 'run')
            os.makedirs(output_directory)
            for number in (1, 2):
                ants.image_write(image, os.path.join(output_directory, 'prob%02d.nii.gz' % number))
            native = Mock(return_value=0)
            with patch.object(module, 'get_lib_fn', return_value=native):
                result = ants.joint_label_fusion(
                    image, image, [image, image], label_list=[image, image * 2],
                    output_prefix=output_directory + os.sep)
            native.assert_called_once()
            self.assertEqual(len(result['probabilityimages']), 2)
            self.assertEqual(result['segmentation_numbers'], [1, 2])


class TestModule_atropos(unittest.TestCase):

    def test_kwargs_forwarded_for_single_and_multiple_inputs(self):
        module = importlib.import_module('ants.segmentation.atropos')
        image = ants.from_numpy(np.ones((4, 4), dtype=np.float32))
        for inputs in (image, [image], (image,), [image, image], (image, image)):
            count = len(inputs) if isinstance(inputs, (list, tuple)) else 1
            with self.subTest(container=type(inputs).__name__, count=count):
                native = Mock(side_effect=RuntimeError('stop before native execution'))
                with patch.object(module, 'get_lib_fn', return_value=native):
                    with self.assertRaisesRegex(RuntimeError, 'stop before native execution'):
                        ants.atropos(inputs, image, v=1, **{'likelihood-model': 'Gaussian'})
                args = native.call_args.args[0]
                self.assertIn('-v', args)
                self.assertEqual(args[args.index('-v') + 1], '1')
                self.assertIn('--likelihood-model', args)
                self.assertEqual(args[args.index('--likelihood-model') + 1], 'Gaussian')

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        # test ANTsPy/ANTsR example
        img = ants.image_read(ants.get_ants_data('r16'))
        img = ants.resample_image(img, (64,64), 1, 0)
        mask = ants.get_mask(img)
        ants.atropos( a = img, m = '[0.2,1x1]', c = '[2,0]',  i = 'kmeans[3]', x = mask )

    def test_multiple_inputs(self):
        img = ants.image_read( ants.get_ants_data("r16"))
        img =  ants.resample_image( img, (64,64), 1, 0 )
        mask = ants.get_mask(img)
        segs1 = ants.atropos( a = img, m = '[0.2,1x1]',
           c = '[2,0]',  i = 'kmeans[3]', x = mask )

        # Use probabilities from k-means seg as priors
        segs2 = ants.atropos( a = img, m = '[0.2,1x1]',
           c = '[2,0]',  i = segs1['probabilityimages'], x = mask )

        # multiple inputs
        feats = [img, ants.iMath(img,"Laplacian"), ants.iMath(img,"Grad") ]
        segs3 = ants.atropos( a = feats, m = '[0.2,1x1]',
           c = '[2,0]',  i = segs1['probabilityimages'], x = mask )


class TestModule_joint_label_fusion(unittest.TestCase):

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        ref = ants.image_read( ants.get_ants_data('r16'))
        ref = ants.resample_image(ref, (50,50),1,0)
        ref = ants.iMath(ref,'Normalize')
        mi = ants.image_read( ants.get_ants_data('r27'))
        mi2 = ants.image_read( ants.get_ants_data('r30'))
        mi3 = ants.image_read( ants.get_ants_data('r62'))
        mi4 = ants.image_read( ants.get_ants_data('r64'))
        mi5 = ants.image_read( ants.get_ants_data('r85'))
        refmask = ants.get_mask(ref)
        refmask = ants.iMath(refmask,'ME',2) # just to speed things up
        ilist = [mi,mi2,mi3,mi4,mi5]
        seglist = [None]*len(ilist)
        for i in range(len(ilist)):
            ilist[i] = ants.iMath(ilist[i],'Normalize')
            mytx = ants.registration(fixed=ref , moving=ilist[i] ,
                type_of_transform = ('Affine') )
            mywarpedimage = ants.apply_transforms(fixed=ref,moving=ilist[i],
                    transformlist=mytx['fwdtransforms'])
            ilist[i] = mywarpedimage
            seg = ants.threshold_image(ilist[i],'Otsu', 3)
            seglist[i] = ( seg ) + ants.threshold_image( seg, 1, 3 ).morphology( operation='dilate', radius=3 )

        r = 2
        pp = ants.joint_label_fusion(ref, refmask, ilist, r_search=2,
                    label_list=seglist, rad=[r]*ref.dimension )
        pp = ants.joint_label_fusion(ref,refmask,ilist, r_search=2, rad=2 )

    def test_max_lab_plus_one(self):
        ref = ants.image_read( ants.get_ants_data('r16'))
        ref = ants.resample_image(ref, (50,50),1,0)
        ref = ants.iMath(ref,'Normalize')
        mi = ants.image_read( ants.get_ants_data('r27'))
        mi2 = ants.image_read( ants.get_ants_data('r30'))
        mi3 = ants.image_read( ants.get_ants_data('r62'))
        mi4 = ants.image_read( ants.get_ants_data('r64'))
        mi5 = ants.image_read( ants.get_ants_data('r85'))
        refmask = ants.get_mask(ref)
        refmask = ants.iMath(refmask,'ME',2) # just to speed things up
        ilist = [mi,mi2,mi3,mi4,mi5]
        seglist = [None]*len(ilist)
        for i in range(len(ilist)):
            ilist[i] = ants.iMath(ilist[i],'Normalize')
            mytx = ants.registration(fixed=ref , moving=ilist[i] ,
                type_of_transform = ('Affine') )
            mywarpedimage = ants.apply_transforms(fixed=ref,moving=ilist[i],
                    transformlist=mytx['fwdtransforms'])
            ilist[i] = mywarpedimage
            seg = ants.threshold_image(ilist[i],'Otsu', 3)
            seglist[i] = ( seg ) + ants.threshold_image( seg, 1, 3 ).morphology( operation='dilate', radius=3 )

        r = 2
        pp = ants.joint_label_fusion(ref, refmask, ilist, r_search=2,
                    label_list=seglist, rad=[r]*ref.dimension, max_lab_plus_one=True )
        pp = ants.joint_label_fusion(ref,refmask,ilist, r_search=2, rad=2,
                                     max_lab_plus_one=True)



class TestModule_kelly_kapowski(unittest.TestCase):

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        img = ants.image_read( ants.get_ants_data('r16') ,2)
        img = ants.resample_image(img, (64,64),1,0)
        mask = ants.get_mask( img )
        segs = ants.kmeans_segmentation( img, k=3, kmask = mask)
        thick = ants.kelly_kapowski(s=segs['segmentation'], g=segs['probabilityimages'][1],
                                    w=segs['probabilityimages'][2], its=45,
                                    r=0.5, m=1)


class TestModule_kmeans(unittest.TestCase):

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        fi = ants.image_read(ants.get_ants_data('r16'))
        fi = ants.n3_bias_field_correction(fi, 2)
        seg = ants.kmeans_segmentation(fi, 3)


class TestModule_label_geometry_measures(unittest.TestCase):

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        fi = ants.resample_image(ants.image_read( ants.get_ants_data('r16') ), (140,140),1,0)
        seg = ants.kmeans_segmentation( fi, 3 )['segmentation']
        geom = ants.label_geometry_measures(seg,fi)
        expected_cols = ['Label', 'VolumeInVoxels', 'VolumeInMillimeters',
       'SurfaceAreaInMillimetersSquared', 'Eccentricity', 'Elongation',
       'Roundness', 'Flatness', 'Centroid_x', 'Centroid_y', 'AxesLength_x',
       'AxesLength_y', 'BoundingBoxLower_x', 'BoundingBoxLower_y',
       'BoundingBoxUpper_x', 'BoundingBoxUpper_y', 'MeanIntensity',
       'SigmaIntensity', 'MinIntensity', 'MaxIntensity',
       'IntegratedIntensity']
        for col in expected_cols:
            self.assertTrue(col in geom.columns)
        # Label column should have int type
        self.assertTrue(np.issubdtype(geom['Label'].dtype, np.integer))
        # So should VolumeInVoxels
        self.assertTrue(np.issubdtype(geom['VolumeInVoxels'].dtype, np.integer))
        # Check math of VolumeInMillimeters
        self.assertTrue(np.allclose(geom['VolumeInMillimeters'], geom['VolumeInVoxels'] * np.prod(fi.spacing), atol=1e-6))
        # should be three rows
        self.assertEqual(geom.shape[0], 3)



class TestModule_prior_based_segmentation(unittest.TestCase):

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_example(self):
        fi = ants.image_read(ants.get_ants_data('r16'))
        seg = ants.kmeans_segmentation(fi,3)
        mask = ants.threshold_image(seg['segmentation'], 1, 1e15)
        priorseg = ants.prior_based_segmentation(fi, seg['probabilityimages'], mask, 0.25, 0.1, 3)


class TestModule_random(unittest.TestCase):

    def setUp(self):
        pass
    def tearDown(self):
        pass

    def test_fuzzy_cmeans(self):
        image = ants.image_read(ants.get_ants_data('r16'))
        mask = ants.get_mask(image)
        fuzzy = ants.fuzzy_spatial_cmeans_segmentation(image, mask, number_of_clusters=3)

    def test_functional_lung(self):
        image = ants.image_read(ants.get_data("mni")).resample_image((4,4,4))
        mask = image.get_mask()
        seg = ants.functional_lung_segmentation(image, mask, verbose=True,
                                                number_of_iterations=1,
                                                number_of_clusters=2,
                                                number_of_atropos_iterations=1)

    def test_anti_alias(self):
        img = ants.image_read(ants.get_data('r16'))
        mask = ants.get_mask(img)
        mask_aa = ants.anti_alias(mask)

class TestJointLabelFusionMaskAndBackground(unittest.TestCase):
    def test_rejects_labels_without_foreground_inside_mask(self):
        module = importlib.import_module('ants.segmentation.joint_label_fusion')
        for dimension in (2, 3):
            image = ants.from_numpy(np.ones((5,) * dimension, dtype=np.float32))
            mask_data = np.zeros(image.shape, dtype=np.float32)
            mask_data[(slice(1, 4),) * dimension] = 1
            for outside_label in (False, True):
                for synthetic_background in (False, True):
                    with self.subTest(dimension=dimension, outside_label=outside_label,
                                      synthetic_background=synthetic_background):
                        labels = np.zeros(image.shape, dtype=np.float32)
                        if outside_label:
                            labels[(0,) * dimension] = 9
                        label = image.new_image_like(labels)
                        with patch.object(module, 'get_lib_fn') as lookup:
                            with self.assertRaisesRegex(ValueError, 'No nonzero atlas labels'):
                                ants.joint_label_fusion(
                                    image, image.new_image_like(mask_data), [image],
                                    label_list=[label], max_lab_plus_one=synthetic_background)
                            lookup.assert_not_called()
                        nptest.assert_array_equal(label.numpy(), labels)

    def test_rejects_initially_empty_mask_for_both_fusion_modes(self):
        module = importlib.import_module('ants.segmentation.joint_label_fusion')
        image = ants.from_numpy(np.ones((5, 5), dtype=np.float32))
        for labels in (None, [image]):
            for no_zeroes in (False, True):
                with self.subTest(labels=labels is not None, no_zeroes=no_zeroes):
                    with patch.object(module, 'get_lib_fn') as lookup:
                        with self.assertRaisesRegex(ValueError, 'target_image_mask is empty'):
                            ants.joint_label_fusion(image, image * 0, [image],
                                                    label_list=labels, no_zeroes=no_zeroes)
                        lookup.assert_not_called()

    def test_no_zeroes_can_empty_mask(self):
        module = importlib.import_module('ants.segmentation.joint_label_fusion')
        image = ants.from_numpy(np.ones((5, 5), dtype=np.float32))
        first = image.new_image_like((np.indices(image.shape)[0] < 2).astype(np.float32))
        for labels in ([image * 0], [first, 1 - first]):
            with self.subTest(atlases=len(labels)):
                with patch.object(module, 'get_lib_fn') as lookup:
                    with self.assertRaisesRegex(ValueError, 'empty.*no_zeroes=True'):
                        ants.joint_label_fusion(image, image.clone(), [image] * len(labels),
                                                label_list=labels, no_zeroes=True)
                    lookup.assert_not_called()

    def test_nonempty_intensity_only_fusion_still_reaches_native(self):
        module = importlib.import_module('ants.segmentation.joint_label_fusion')
        image = ants.from_numpy(np.ones((5, 5), dtype=np.float32))
        native = Mock(return_value=0)
        with patch.object(module, 'get_lib_fn', return_value=native):
            result = ants.joint_label_fusion(image, image, [image], label_list=None)
        native.assert_called_once()
        self.assertNotIn('-l', native.call_args.args[0])
        self.assertIsInstance(result, ants.ANTsImage)

    def test_background_atlas_is_allowed_when_another_supplies_foreground(self):
        module = importlib.import_module('ants.segmentation.joint_label_fusion')
        image = ants.from_numpy(np.ones((5, 5), dtype=np.float32))

        class NativeBoundaryReached(Exception):
            pass

        for synthetic_background in (False, True):
            with self.subTest(synthetic_background=synthetic_background):
                native = Mock(side_effect=NativeBoundaryReached)
                with patch.object(module, 'get_lib_fn', return_value=native):
                    with self.assertRaises(NativeBoundaryReached):
                        ants.joint_label_fusion(
                            image, image, [image, image], label_list=[image * 0, image.clone()],
                            max_lab_plus_one=synthetic_background)
                native.assert_called_once()

    def test_joint_fusion_respects_target_mask_and_preserves_background(self):
        import tempfile
        from pathlib import Path
        module = importlib.import_module('ants.segmentation.joint_label_fusion')
        image = ants.from_numpy(np.ones((5, 5), dtype='float32'))
        mask_data = np.zeros((5, 5), dtype='float32')
        mask_data[1:4, 1:4] = 1
        mask = ants.from_numpy(mask_data)
        labels = np.zeros((5, 5), dtype='float32')
        labels[2, 2] = 2
        labels[0, 0] = 9  # Outside the target mask; must not set the background code.
        foreground = ants.from_numpy((labels == 2).astype('float32'))
        for background_code in (False, True):
            label = ants.from_numpy(labels)
            with tempfile.TemporaryDirectory() as directory:
                prefix = str(Path(directory) / 'fusion_')
                def fuse(args):
                    ants.image_write(foreground, prefix + 'prob02.nii.gz')
                    if background_code:
                        self.assertEqual(label[1, 1], 3)
                        ants.image_write(1 - foreground, prefix + 'prob03.nii.gz')
                    return 0
                with patch.object(module, 'process_arguments', side_effect=lambda args: args), patch.object(module, 'get_lib_fn', return_value=fuse):
                    result = ants.joint_label_fusion(image, mask, [image], label_list=[label], output_prefix=prefix, max_lab_plus_one=background_code)
                np.testing.assert_array_equal(result['segmentation'].numpy(), foreground.numpy() * 2)

if __name__ == '__main__':
    run_tests()
