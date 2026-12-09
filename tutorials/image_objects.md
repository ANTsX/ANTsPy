# Image objects, indexing, and array order

An `ANTsImage` combines pixel values with a voxel grid and physical geometry:
`shape`, `spacing`, `origin`, and `direction`. Components are values stored at
each voxel, such as three displacement components or several tissue
probabilities. They are separate from the image dimensions.

Run the examples below in order. They use this small scalar image with
non-default physical geometry:

```python
import ants
import numpy as np

data = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
image = ants.from_numpy(
    data,
    origin=(10, 20, 30),
    spacing=(1, 1.5, 2),
    direction=np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
)
```

The export sections additionally require NiBabel, SimpleITK, or PyTorch for
their respective examples.

## Pixel types

ANTsPy images can have pixel types `float32`, `float64`, `uint8`, and `uint32`,
but many image processing operations return `float32`. The `float64` type is
provided for compatibility with ants.registration and ants.appply_transforms,
which can use float64 internally. The `uint8` and `uint32` types are used as
masks and label images.

```python
f = ants.from_numpy(data, pixeltype="float64")
m = ants.image_read("moving.nii.gz", pixeltype="double")
assert image.pixeltype == "float64"
# registration with double precision
reg = ants.registration(fixed=f, moving=m, type_of_transform="SyN", singleprecison=False)
# But many other ops use float32
image = f + f # returns float32
corrected = ants.n4_bias_field_correction(f) # returns float32
```

Generally, expect continuous-valued images to be `float32` unless otherwise documented.
Masks, labels and other discrete-valued images will usually be `uint8` or `uint32`.
sUse `image.pixeltype` to check the type of an image.


## Dimensions, components, and physical coordinates

For a scalar 3D image, `image.shape` is `(X, Y, Z)` and `image.dimension` is 3.
A multicomponent 3D image has the same spatial shape and dimension, with
`image.components == C` and `image.has_components == True`. Its `numpy()` array
has shape `(X, Y, Z, C)`.

The letters X, Y, and Z name voxel-grid axes. They do not guarantee particular
anatomical directions. ANTsPy uses ITK's LPS physical coordinate convention:
positive world coordinates point left, posterior, and superior. For voxel index
`(i, j, k)`, the physical position is:

```python
i, j, k = 1, 2, 3
point_from_matrix = np.asarray(image.origin) + image.direction @ (
    np.asarray(image.spacing) * np.array([i, j, k])
)
```

Use ANTsPy's conversion functions to perform this calculation without applying
the matrix yourself:

```python
point = ants.transform_index_to_physical_point(image, (1, 2, 3))
np.testing.assert_allclose(point, point_from_matrix)  # (7, 21, 36)
index = ants.transform_physical_point_to_index(image, point)
np.testing.assert_allclose(index, (1, 2, 3))
```

The index passed to `transform_index_to_physical_point()` is zero-based, just
like image indexing. The returned point uses the image's LPS physical geometry.

Indices are zero-based voxel locations, not physical coordinates. Images with
equal shapes can still occupy different physical grids. Check origin, spacing,
and direction before combining images voxel by voxel.

A scalar 4D image, often a time series, has shape `(X, Y, Z, T)`.
Its fourth axis is an image dimension, not a component axis. For example,
`ants.from_numpy(data)` makes a scalar 4D image from a four-dimensional array;
`ants.from_numpy(data, has_components=True)` interprets the last axis as
components and makes a multicomponent 3D image instead.

## Array layouts at a glance

For a 3D image with C components:

| Interface | Scalar array shape | Multicomponent array shape |
| --- | --- | --- |
| `image.numpy()` | `(X, Y, Z)` | `(X, Y, Z, C)` |
| `image.view()` | `(X, Y, Z)` | `(X, Y, Z, C)` |
| `ants.from_numpy(data, has_components=...)` input | `(X, Y, Z)` | `(X, Y, Z, C)` |
| `ants.to_nibabel_nifti(image)` data | `(X, Y, Z)` | `(X, Y, Z, 1, C)` |
| `sitk.GetArrayFromImage(ants.to_sitk(image))` | `(Z, Y, X)` | `(Z, Y, X, C)` |

For 2D images, omit Z in the ANTsPy and SimpleITK layouts. The NiBabel adapter
requires at least three image dimensions. For scalar 4D images, `numpy()` and
`view()` use `(X, Y, Z, T)`; SimpleITK's array interface reverses those image
axes to `(T, Z, Y, X)`. A multicomponent 4D image's `numpy()` array has shape
`(X, Y, Z, T, C)`.

## Indexing ANTsImage objects

Scalar images support integer and slice indexing in voxel-grid order:

```python
voxel = image[1, 2, 3]       # same value as data[1, 2, 3]
plane = image[:, :, 2]      # a 2D ANTsImage
region = image[1:3, 1:4, :] # a 3D ANTsImage
line = image[1, 2, :]       # a 1D NumPy array
```

Scalar image indexing returns an `ANTsImage` when at least two dimensions remain;
otherwise it returns a NumPy array or scalar. Omitted trailing indices are full
slices. Slice stops are exclusive for the examples above. For a spatial crop
with explicit bounds and geometry, use `ants.crop_indices()`.

An ANTsImage mask selects values into an array. Assignment changes the image:

```python
mask = image > 50
selected = image[mask]      # a 1D array of selected scalar values
image[mask] = 0
image[0:2, :, :] = 10
```

Image-mask selection checks physical-space consistency. `ANTsImage` is not a
complete replacement for NumPy indexing: scalar booleans, floating-point
indices, `None`, ellipses, and index arrays are not supported for image reads.
Image reads require nonnegative integer indices and slice starts, and slice
steps must be omitted or equal to 1. Negative slice stops count from the end
of the axis, as in `image[:, :, 2:-1]`. Empty slice ranges and bounds outside
the image raise an error; bounds are not clipped to the image size.
Use `image.numpy()` for advanced indexing, strided or reversed slices, and
NumPy's full negative-index behavior.

For multicomponent images, spatial subvolume reads such as
`vector_image[1:3, 1:4, :]` operate on every component. Reads with at least
two spatial dimensions remaining return a multicomponent ANTsImage. Voxel
and line reads return independent NumPy arrays with components last:

```python
voxel = vector_image[1, 2, 3]  # shape (components,)
line = vector_image[1, 2, :]   # shape (Z, components)
plane = vector_image[:, :, 2] # a 2D multicomponent ANTsImage
```

The component axis is retained even for single-component vector images.
There is no extra
component index in ANTsImage bracket reads. Use `split_channels()` to obtain
scalar images or index the channels-last NumPy array to select individual
components. Spatial assignment applies to every component:
`vector_image[1:3, 1:4, :] = 0`. A scalar ANTsImage mask can also select voxels
across all components: `vector_image[mask]` returns an independent NumPy array
with shape `(selected_voxels, components)`. The component axis is retained for
single-component vector images, and an empty selection has shape `(0, components)`.
The mask must occupy the same physical space as the image. Mask assignment,
such as `vector_image[mask] = values`, writes all components of the selected voxels.
To edit individual components in place, use the channels-last shared array returned by
`view()`.

## NumPy copies and shared views

`numpy()` returns an independent copy, always with components last. Changes to
the copy do not change the image. `new_image_like()` accepts this same layout
and retains the reference image's geometry:

```python
array = image.numpy()
array[1, 2, 3] = -1
updated = image.new_image_like(array)
```

`ants.from_numpy(array, has_components=True)` also expects components last.
Pass origin, spacing, and direction when constructing an image from an array
without a reference image; a NumPy array alone does not store this geometry.

`view()` shares the native buffer for scalar and vector images. It uses the
same channels-last layout as `numpy()`:

```python
vector_data = np.stack([data, data + 1000, data + 2000], axis=-1)
vector_image = ants.from_numpy(
    vector_data, has_components=True,
    origin=image.origin, spacing=image.spacing, direction=image.direction,
)

array = vector_image.numpy()  # (4, 5, 6, 3)
view = vector_image.view()    # (4, 5, 6, 3)
assert array[1, 2, 3, 0] == view[1, 2, 3, 0]
view[1, 2, 3, 0] = -1        # changes component 0 of the image
```

The native buffer stores a voxel's components together. `view()` presents that
buffer with spatial axes in image order and components last, without copying
the data. `numpy()` copies that view. Axis order does not imply C-contiguous
storage; use `np.ascontiguousarray()` if a consumer requires it.

For scalar images, `single_components=True` adds a singleton component axis:
both `numpy(single_components=True)` and `view(single_components=True)` give
`(X, Y, Z, 1)`.

Keep the owning image alive while using a shared view. RGB images use the same
contract: `view()` shares the original RGB pixels and `numpy()` returns an
independent copy, both with the three components last:

```python
rgb_data = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
rgb_image = ants.from_numpy(rgb_data, is_rgb=True)
rgb_array = rgb_image.numpy()
np.testing.assert_array_equal(rgb_array, rgb_data)
rgb_view = rgb_image.view()
rgb_view[1, 2] = [255, 0, 0]  # changes the RGB image
np.testing.assert_array_equal(rgb_image.numpy()[1, 2], [255, 0, 0])
```

### Changes to indexing in ANTsPy 0.7.0

The `channels_first` attribute in ANTsImage objects is removed. Use `np.moveaxis()`
to reorder the channels-last array returned by `numpy()` or `view()` if another library
requires a different layout.

Code written for the previous components-first `view()` layout must update its
component indexing. To obtain that earlier array order explicitly, use
`np.moveaxis(vector_image.view(), -1, 0)`.


## Merging and splitting components

`merge_channels()` combines scalar images in list order. Inputs should have
matching shapes, physical geometry, and pixel types. It adds components at each
voxel rather than a new spatial or time dimension. `split_channels()` returns
scalar images in the same component order, retaining the spatial geometry:

```python
first = ants.from_numpy(data)
second = ants.from_numpy(data + 1000)
merged = ants.merge_channels([first, second])
assert merged.shape == first.shape
assert merged.components == 2
np.testing.assert_array_equal(merged.numpy()[..., 0], first.numpy())
np.testing.assert_array_equal(merged.numpy()[..., 1], second.numpy())

channels = ants.split_channels(merged)
np.testing.assert_array_equal(channels[0].numpy(), first.numpy())
np.testing.assert_array_equal(channels[1].numpy(), second.numpy())
```

A one-component vector image still has a component axis in `numpy()` because
`has_components` is true. An ordinary scalar image omits that axis by default.

## Exporting to NiBabel

Use `ants.to_nibabel_nifti()` to carry geometry into a NiBabel NIfTI image.
The adapter retains voxel-axis order. A 3D vector image becomes a five-dimensional
array, with a singleton fourth (time) axis and components on the fifth:

```python
nib_image = ants.to_nibabel_nifti(vector_image)
nib_array = np.asarray(nib_image.dataobj)  # (X, Y, Z, 1, C)
np.testing.assert_array_equal(nib_array[:, :, :, 0, :], vector_image.numpy())
restored = ants.from_nibabel_nifti(nib_image)
```

For scalar 3D and scalar 4D images the data shapes remain `(X, Y, Z)` and
`(X, Y, Z, T)`. Use the vector example for 3D multicomponent data; do not treat
it as a recipe for exporting multicomponent time series.

NiBabel uses RAS+ world coordinates. The adapter converts the image's LPS
geometry to an RAS affine without flipping or reordering the voxel array.
Consequently, RAS world coordinates are `(-L, -P, S)` for the same physical
point. Constructing `nib.Nifti1Image(image.numpy(), np.eye(4))` would discard the
original geometry. See [NiBabel's coordinate-system documentation](https://nipy.org/nibabel/coordinate_systems.html).

## Exporting to SimpleITK

SimpleITK image indices use `(x, y, z)`, while its NumPy interface reverses
spatial axes and keeps vector components last:

```python
import SimpleITK as sitk

sitk_image = ants.to_sitk(vector_image)
sitk_array = sitk.GetArrayFromImage(sitk_image)  # (Z, Y, X, C)
np.testing.assert_array_equal(
    sitk_array[3, 2, 1, :], vector_image.numpy()[1, 2, 3, :]
)
restored = ants.from_sitk(sitk_image)
```

The adapter preserves LPS origin, spacing, and direction. It handles the
different array orders internally; do not transpose the ANTsImage yourself
before calling `to_sitk()`. The adapter treats images with only one component as
scalar, so a one-component vector's explicit component axis is not retained on
a round trip. See [SimpleITK's image and array conventions](https://simpleitk.org/SimpleITK-Notebooks/01_Image_Basics.html).

## Exporting for PyTorch

PyTorch's `Conv3d` input convention is `(N, C, D, H, W)`. Choose and consistently
apply a mapping from image axes to the model's spatial axes. This example uses
`D=Z`, `H=Y`, and `W=X`, with one image per batch:

```python
import torch

# Works for a scalar or multicomponent 3D ANTsImage.
image = vector_image
array = image.numpy(single_components=True)       # (X, Y, Z, C)
batch = np.ascontiguousarray(
    array.transpose(3, 2, 1, 0)[None, ...], dtype=np.float32
)                                                # (1, C, Z, Y, X)
tensor = torch.from_numpy(batch)
```

For a scalar image C is 1. For 2D images, use
`array.transpose(2, 1, 0)[None, ...]` to obtain `(1, C, Y, X)`.
A model trained with spatial order `(X, Y, Z)` instead needs
`np.moveaxis(array, -1, 0)[None, ...]`; PyTorch itself does not assign anatomical
meaning to D, H, and W. See the [Conv3d input specification](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv3d.html).

[torch.from_numpy()](https://docs.pytorch.org/docs/stable/generated/torch.from_numpy.html)
shares memory with `batch`, which is independent of the
original ANTsImage. The tensor contains no origin, spacing, or direction.
Retain the reference image and undo the axis permutation when returning a
prediction on the same grid:

```python
# Here tensor stands in for a prediction with the same shape and components.
result = tensor[0].detach().cpu().numpy().transpose(3, 2, 1, 0)
if not image.has_components:
    result = result[..., 0]
prediction_image = image.new_image_like(result)
```

Use `new_image_like()` only when the output has the reference grid and expected
component count. Resampling or changing the model's output grid requires
corresponding geometry. Permuting array axes changes indexing; it does not
reorient or resample an image in physical space.
