"""Image operations and exports use a fixed component-axis convention."""

import pickle
from copy import deepcopy

import numpy as np
import numpy.testing as npt
import pytest

import ants


def vector_image(shape=(4, 5, 6), components=3):
    data = np.arange(np.prod(shape) * components, dtype=np.float32).reshape(
        shape + (components,)
    )
    direction = np.eye(len(shape))
    direction[:2, :2] = [[0, -1], [1, 0]]
    return ants.from_numpy(
        data, has_components=True,
        origin=tuple(range(10, 10 + len(shape))),
        spacing=tuple(1 + i / 2 for i in range(len(shape))),
        direction=direction,
    ), data


def assert_same_image(actual, expected):
    assert actual.shape == expected.shape
    assert actual.components == expected.components
    npt.assert_array_equal(actual.numpy(), expected.numpy())
    npt.assert_allclose(actual.origin, expected.origin)
    npt.assert_allclose(actual.spacing, expected.spacing)
    npt.assert_allclose(actual.direction, expected.direction)


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 6), (4, 5, 6, 2)])
@pytest.mark.parametrize("components", [1, 3])
def test_vector_array_layout_and_memory(shape, components):
    image, data = vector_image(shape, components)
    assert not hasattr(image, "channels_first")
    npt.assert_array_equal(image.numpy(), data)
    view = image.view()
    npt.assert_array_equal(view, data)
    assert np.shares_memory(view, image.view())
    exported = image.numpy()
    assert not np.shares_memory(exported, view)
    exported[...] = -1
    npt.assert_array_equal(image.numpy(), data)
    view[(1,) * len(shape) + (components - 1,)] = -2
    data[(1,) * len(shape) + (components - 1,)] = -2
    npt.assert_array_equal(image.numpy(), data)


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 6)])
def test_rgb_array_layout_and_memory(shape):
    data = np.arange(np.prod(shape) * 3, dtype=np.uint8).reshape(shape + (3,))
    image = ants.from_numpy(data, is_rgb=True)
    view = image.view()
    assert view.shape == data.shape
    assert view.dtype == data.dtype
    npt.assert_array_equal(view, data)
    npt.assert_array_equal(image.view(True), data)
    assert np.shares_memory(view, image.view())

    # numpy() must make a stable, independent copy of the RGB buffer.
    exported = image.numpy()
    npt.assert_array_equal(exported, data)
    npt.assert_array_equal(image.numpy(True), data)
    assert not np.shares_memory(exported, view)
    exported[...] = 255
    npt.assert_array_equal(image.rgb_to_vector().numpy(), data)

    # Read through a separate conversion to verify writes reach the RGB image.
    voxel = (1,) * len(shape)
    view[voxel] = [7, 11, 19]
    data[voxel] = [7, 11, 19]
    npt.assert_array_equal(image.rgb_to_vector().numpy(), data)
    image[voxel] = [23, 29, 31]
    data[voxel] = [23, 29, 31]
    npt.assert_array_equal(view, data)
    npt.assert_array_equal(image.numpy(), data)

    # The exported copy remains valid after the image and its views are gone.
    del image, view
    npt.assert_array_equal(exported, np.full(data.shape, 255, dtype=np.uint8))


def test_scalar_array_layout_and_mask_indexing():
    data = np.arange(120, dtype=np.float32).reshape(4, 5, 6)
    image = ants.from_numpy(data)
    npt.assert_array_equal(image.view(), data)
    npt.assert_array_equal(image.numpy(True), data[..., None])
    npt.assert_array_equal(image.view(True), data[..., None])
    npt.assert_array_equal(image[1, 2, 3], data[1, 2, 3])
    npt.assert_array_equal(image[1, :, :].numpy(), data[1, :, :])
    npt.assert_array_equal(image[1, 2, :], data[1, 2, :])
    mask = image > 10
    npt.assert_array_equal(image[mask], data[data > 10])
    image[mask] = -1
    data[data > 10] = -1
    npt.assert_array_equal(image.numpy(), data)


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 6)])
@pytest.mark.parametrize("components", [1, 3])
def test_vector_spatial_assignment(shape, components):
    image, data = vector_image(shape, components)
    region = (slice(1, 3),) + (slice(None),) * (len(shape) - 1)
    image[region] = -5
    data[region] = -5
    npt.assert_array_equal(image.numpy(), data)

    replacement = image.new_image_like(data + 10)
    image[:] = replacement
    data = data + 10
    npt.assert_array_equal(image.numpy(), data)

    mask_data = np.indices(shape)[0] == 2
    mask = ants.split_channels(image)[0].new_image_like(mask_data.astype(np.uint8))
    image[mask] = np.arange(components, dtype=np.float32)
    data[mask_data] = np.arange(components, dtype=np.float32)
    npt.assert_array_equal(image.numpy(), data)


def test_index_to_physical_point_with_geometry():
    vector, _ = vector_image()
    image = ants.split_channels(vector)[0]
    index = (1, 2, 3)
    expected = np.asarray(image.origin) + image.direction @ (
        np.asarray(image.spacing) * index
    )
    point = ants.transform_index_to_physical_point(image, index)
    npt.assert_allclose(point, expected)
    npt.assert_allclose(ants.transform_physical_point_to_index(image, point), index)


@pytest.mark.parametrize("operation", ["clone", "crop_indices", "crop_image", "reorient", "resample", "slice"])
def test_channel_order_through_operations(operation):
    image, _ = vector_image()
    mask = ants.split_channels(image)[0] * 0
    mask[1:3, 1:4, 1:5] = 1

    def apply(img):
        if operation == "clone":
            return img.clone("double")
        if operation == "crop_indices":
            return ants.crop_indices(img, (1, 1, 1), (3, 4, 5))
        if operation == "crop_image":
            return ants.crop_image(img, mask)
        if operation == "reorient":
            return img.reorient_image2("LPI")
        if operation == "resample":
            return ants.resample_image(img, (3, 4, 5), use_voxels=True, interp_type=1)
        return img[1:3, 1:4, 1:5]

    actual = apply(image)
    expected = ants.merge_channels([apply(channel) for channel in ants.split_channels(image)])
    assert_same_image(actual, expected)
    npt.assert_array_equal(actual.view(), actual.numpy())


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 6)])
def test_channel_order_through_reconstruction_and_io(tmp_path, shape):
    image, data = vector_image(shape)
    channels = ants.split_channels(image)
    for component, channel in enumerate(channels):
        npt.assert_array_equal(channel.numpy(), data[..., component])
        npt.assert_allclose(channel.direction, image.direction)
        npt.assert_allclose(channel.origin, image.origin)
        npt.assert_allclose(channel.spacing, image.spacing)
    assert_same_image(ants.merge_channels(channels), image)
    assert_same_image(image.new_image_like(data), image)
    assert_same_image(ants.from_numpy_like(data, image), image)
    npt.assert_array_equal((image + 2).numpy(), data + 2)
    assert_same_image(image + image, image.new_image_like(data * 2))
    assert_same_image(pickle.loads(pickle.dumps(image)), image)
    assert_same_image(deepcopy(image), image)
    path = str(tmp_path / "vector.npy")
    ants.image_write(image, path)
    npt.assert_array_equal(np.load(path), data)
    assert_same_image(ants.image_read(path), image)


@pytest.mark.parametrize("has_components", [False, True])
@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 6)])
def test_new_image_like_invalid_shape(shape, has_components):
    image, _ = vector_image(shape)
    if not has_components:
        image = ants.split_channels(image)[0]
    expected_shape = image.numpy().shape
    invalid_shapes = [(), expected_shape[:-1], (9,) + expected_shape[1:]]
    if has_components:
        invalid_shapes.extend([shape + (2,), (image.components,) + shape])
    for invalid_shape in invalid_shapes:
        with pytest.raises(ValueError) as error:
            image.new_image_like(np.zeros(invalid_shape, dtype=np.float32))
        message = str(error.value)
        assert str(invalid_shape) in message
        assert str(expected_shape) in message


@pytest.mark.parametrize("value", [False, True])
def test_removed_channel_layout_attribute_assignment(value):
    image, data = vector_image()
    with pytest.raises(AttributeError, match="channels_first has been removed"):
        image.channels_first = value
    assert not hasattr(image, "channels_first")
    npt.assert_array_equal(image.view(), data)
    npt.assert_array_equal(image.numpy(), data)


def test_removed_channel_layout_arguments():
    image = ants.from_numpy(np.zeros((4, 5), dtype=np.float32))
    with pytest.raises(TypeError, match="channels_first"):
        ants.merge_channels([image], channels_first=True)
    with pytest.raises(TypeError, match="channels_first"):
        image.numpy(channels_first=True)


def test_nibabel_vector_export_layout_and_geometry():
    pytest.importorskip("nibabel")
    image, data = vector_image()
    exported = ants.to_nibabel_nifti(image)
    npt.assert_array_equal(np.asarray(exported.dataobj), data[:, :, :, None, :])
    lps_affine = np.eye(4)
    lps_affine[:3, :3] = image.direction @ np.diag(image.spacing)
    lps_affine[:3, 3] = image.origin
    npt.assert_allclose(exported.affine, np.diag([-1, -1, 1, 1]) @ lps_affine)
    assert_same_image(ants.from_nibabel_nifti(exported), image)


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 6), (4, 5, 6, 2)])
@pytest.mark.parametrize("components", [1, 3])
def test_sitk_vector_export_layout_and_geometry(shape, components):
    sitk = pytest.importorskip("SimpleITK")
    image, data = vector_image(shape, components)
    exported = ants.to_sitk(image)
    axes = tuple(reversed(range(len(shape)))) + (len(shape),)
    expected = data.transpose(axes)
    if components == 1:
        expected = expected[..., 0]
    npt.assert_array_equal(sitk.GetArrayFromImage(exported), expected)
    npt.assert_allclose(exported.GetOrigin(), image.origin)
    npt.assert_allclose(exported.GetSpacing(), image.spacing)
    npt.assert_allclose(exported.GetDirection(), image.direction.ravel())
    restored = ants.from_sitk(exported)
    if components == 1:
        assert not restored.has_components
        assert_same_image(restored, ants.split_channels(image)[0])
    else:
        assert_same_image(restored, image)


def test_pytorch_export_and_reconstruction():
    torch = pytest.importorskip("torch")
    image, data = vector_image()
    batch = np.ascontiguousarray(image.numpy().transpose(3, 2, 1, 0)[None])
    tensor = torch.from_numpy(batch)
    assert tensor.shape == (1, 3, 6, 5, 4)
    assert tensor[0, 2, 3, 2, 1].item() == data[1, 2, 3, 2]
    restored = tensor[0].detach().cpu().numpy().transpose(3, 2, 1, 0)
    assert_same_image(image.new_image_like(restored), image)
