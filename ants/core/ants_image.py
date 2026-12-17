

__all__ = ['ANTsImage',
           'copy_image_info',
           'set_origin',
           'get_origin',
           'set_direction',
           'get_direction',
           'set_spacing',
           'get_spacing',
           'is_image',
           'from_pointer']

import os

import numpy as np
import pandas as pd

from functools import partialmethod
import inspect

import ants
from ants.internal import get_lib_fn, is_integer

from ._pixel_types import (
    _supported_ptypes,
    _supported_dtypes,
    _itk_to_npy_map,
    _npy_to_itk_map,
)


class ANTsImage(object):

    def __init__(self, pointer):
        """
        Initialize an ANTsImage.

        Creating an ANTsImage requires a pointer to an underlying ITK image that
        is stored via a nanobind class wrapping a AntsImage struct.

        Arguments
        ---------
        pointer : nb::class
            nanobind class wrapping the struct holding the pointer to the underlying ITK image object

        """
        self.pointer = pointer
        self._array = None

    def __setattr__(self, name, value):
        if name == "channels_first":
            raise AttributeError(
                "ANTsImage.channels_first has been removed. Image arrays use "
                "channels-last ordering. Use np.moveaxis(image.numpy(), -1, 0) "
                "to export a channels-first array."
            )
        super().__setattr__(name, value)

    @property
    def _libsuffix(self):
        return str(type(self.pointer)).split('AntsImage')[-1].split("'")[0]

    @property
    def shape(self):
        return tuple(get_lib_fn('getShape')(self.pointer))

    @property
    def physical_shape(self):
        return tuple([round(sh*sp,3) for sh,sp in zip(self.shape, self.spacing)])

    @property
    def is_rgb(self):
        return 'RGB' in self._libsuffix

    @property
    def has_components(self):
        suffix = self._libsuffix
        return suffix.startswith('V') or suffix.startswith('RGB')

    @property
    def components(self):
        if not self.has_components:
            return 1

        return get_lib_fn('getComponents')(self.pointer)

    @property
    def pixeltype(self):
        ptype = self._libsuffix[:-1]
        if self.has_components:
            if self.is_rgb:
                ptype = ptype[3:]
            else:
                ptype = ptype[1:]

        ptype_map = {'UC': 'unsigned char',
                     'UI': 'unsigned int',
                     'F': 'float',
                     'D': 'double'}
        return ptype_map[ptype]

    @property
    def dtype(self):
        return _itk_to_npy_map[self.pixeltype]

    @property
    def dimension(self):
        return int(self._libsuffix[-1])

    @property
    def spacing(self):
        """
        Get image spacing

        Returns
        -------
        tuple
        """
        return tuple(get_lib_fn('getSpacing')(self.pointer))

    def set_spacing(self, new_spacing):
        """
        Set image spacing

        Arguments
        ---------
        new_spacing : tuple or list
            updated spacing for the image.
            should have one value for each dimension

        Returns
        -------
        None
        """
        if isinstance(new_spacing, np.ndarray):
            new_spacing = new_spacing.tolist()
        if not isinstance(new_spacing, (tuple, list)):
            raise ValueError('arg must be tuple or list')
        if len(new_spacing) != self.dimension:
            raise ValueError('must give a spacing value for each dimension (%i)' % self.dimension)

        get_lib_fn('setSpacing')(self.pointer, new_spacing)

    @property
    def origin(self):
        """
        Get image origin

        Returns
        -------
        tuple
        """
        return tuple(get_lib_fn('getOrigin')(self.pointer))

    def set_origin(self, new_origin):
        """
        Set image origin

        Arguments
        ---------
        new_origin : tuple or list
            updated origin for the image.
            should have one value for each dimension

        Returns
        -------
        None
        """
        if isinstance(new_origin, np.ndarray):
            new_origin = new_origin.tolist()
        if not isinstance(new_origin, (tuple, list)):
            raise ValueError('arg must be tuple or list')
        if len(new_origin) != self.dimension:
            raise ValueError('must give a origin value for each dimension (%i)' % self.dimension)

        get_lib_fn('setOrigin')(self.pointer, new_origin)

    @property
    def direction(self):
        """
        Get image direction

        Returns
        -------
        tuple
        """
        return np.array(get_lib_fn('getDirection')(self.pointer)).reshape(self.dimension,self.dimension)

    def set_direction(self, new_direction):
        """
        Set the image direction-cosine matrix, following ITK conventions.

        Arguments
        ---------
        new_direction : numpy.ndarray or tuple or list
            Matrix with shape (dimension, dimension), supplied by rows.
            Column j contains the direction cosines of image axis j relative
            to the physical coordinate axes.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the argument is not an array, tuple, or list, or does not have
            exactly dimension rows and dimension columns.
        """
        if isinstance(new_direction, (tuple,list)):
            new_direction = np.asarray(new_direction)

        if not isinstance(new_direction, np.ndarray):
            raise ValueError('arg must be np.ndarray or tuple or list')
        expected_shape = (self.dimension, self.dimension)
        if new_direction.shape != expected_shape:
            raise ValueError('direction matrix must have shape %s, got %s'
                             % (expected_shape, new_direction.shape))

        get_lib_fn('setDirection')(self.pointer, new_direction)

    @property
    def orientation(self):
        if self.dimension == 3:
            return self.get_orientation()
        else:
            return None

    def view(self, single_components=False):
        """
        Get a numpy array providing direct, shared access to the image data.
        IMPORTANT: If you alter the view, then the underlying image data
        will also be altered.

        Spatial axes follow image.shape. Multicomponent images have components
        last: (X, Y, Z, C) for a 3D image, matching numpy(). Scalar images have
        shape (X, Y, Z), or (X, Y, Z, 1) when single_components is True.

        Unlike numpy, ANTsImage views do not track ownership, so you must keep
        the owning image alive while using the view.

        Arguments
        ---------
        single_components : boolean (default is False)
            if True, keep the extra component dimension in returned array even
            if image only has one component (i.e. self.has_components == False)

        Returns
        -------
        ndarray
        """
        img = self
        dtype = img.dtype
        shape = img.shape[::-1]
        if img.has_components or (single_components == True):
            shape = list(shape) + [img.components]
        memview = get_lib_fn('toNumpy')(img.pointer)
        array = np.asarray(memview).view(dtype = dtype).reshape(shape).view(np.ndarray).T
        if img.has_components or (single_components == True):
            array = np.moveaxis(array, 0, -1)
        return array

    def numpy(self, single_components=False):
        """
        Get a numpy array copy representing the underlying image data. Altering
        this ndarray will have NO effect on the underlying image data.

        Spatial axes follow image.shape. Multicomponent images always have
        components last: (X, Y, Z, C) for a 3D image. Scalar images have shape
        (X, Y, Z), or (X, Y, Z, 1) when single_components is True.

        Arguments
        ---------
        single_components : boolean (default is False)
            if True, keep the extra component dimension in returned array even
            if image only has one component (i.e. self.has_components == False)

        Returns
        -------
        ndarray
        """
        return np.array(self.view(single_components=single_components), copy=True, dtype=self.dtype)

    def astype(self, dtype):
        """
        Cast & clone an ANTsImage to a given numpy datatype.

        Map:
            uint8   : unsigned char
            uint32  : unsigned int
            float32 : float
            float64 : double
        """
        if dtype not in _supported_dtypes:
            raise ValueError('Datatype %s not supported. Supported types are %s' % (dtype, _supported_dtypes))

        pixeltype = _npy_to_itk_map[dtype]
        return self.clone(pixeltype)

    def to_file(self, filename):
        """
        Write the ANTsImage to file

        Args
        ----
        filename : string
            filepath to which the image will be written
        """
        filename = os.path.expanduser(filename)
        get_lib_fn('toFile')(self.pointer, filename)
    to_filename = to_file

    def apply(self, fn):
        """
        Apply an arbitrary function to ANTsImage.

        Args
        ----
        fn : python function or lambda
            function to apply to ENTIRE image at once

        Returns
        -------
        ANTsImage
            image with function applied to it
        """
        this_array = self.numpy()
        new_array = fn(this_array)
        return self.new_image_like(new_array)

    ## NUMPY FUNCTIONS ##
    def abs(self, axis=None):
        """ Return absolute value of image """
        return np.abs(self.numpy())
    def mean(self, axis=None):
        """ Return mean along specified axis """
        return self.numpy().mean(axis=axis)
    def median(self, axis=None):
        """ Return median along specified axis """
        return np.median(self.numpy(), axis=axis)
    def std(self, axis=None):
        """ Return std along specified axis """
        return self.numpy().std(axis=axis)
    def sum(self, axis=None, keepdims=False):
        """ Return sum along specified axis """
        return self.numpy().sum(axis=axis, keepdims=keepdims)
    def min(self, axis=None):
        """ Return min along specified axis """
        return self.numpy().min(axis=axis)
    def max(self, axis=None):
        """ Return max along specified axis """
        return self.numpy().max(axis=axis)
    def range(self, axis=None):
        """ Return range tuple along specified axis """
        return (self.min(axis=axis), self.max(axis=axis))
    def argmin(self, axis=None):
        """ Return argmin along specified axis """
        return self.numpy().argmin(axis=axis)
    def argmax(self, axis=None):
        """ Return argmax along specified axis """
        return self.numpy().argmax(axis=axis)
    def argrange(self, axis=None):
        """ Return argrange along specified axis """
        amin = self.argmin(axis=axis)
        amax = self.argmax(axis=axis)
        if axis is None:
            return (amin, amax)
        else:
            return np.stack([amin, amax]).T
    def flatten(self):
        """ Flatten image data """
        return self.numpy().flatten()
    def nonzero(self):
        """ Return non-zero indices of image """
        return self.numpy().nonzero()
    def unique(self, sort=False):
        """ Return unique set of values in image """
        unique_vals = np.unique(self.numpy())
        if sort:
            unique_vals = np.sort(unique_vals)
        return unique_vals

    ## OVERLOADED OPERATORS ##
    def __add__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = this_array + other
        return self.new_image_like(new_array)

    __radd__ = __add__

    def __sub__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = this_array - other
        return self.new_image_like(new_array)

    def __rsub__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = other - this_array
        return self.new_image_like(new_array)

    def __mul__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = this_array * other
        return self.new_image_like(new_array)

    __rmul__ = __mul__

    def __truediv__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = this_array / other
        return self.new_image_like(new_array)

    def __pow__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = this_array ** other
        return self.new_image_like(new_array)

    def __gt__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = this_array > other
        return self.new_image_like(new_array.astype('uint8'))

    def __ge__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = this_array >= other
        return self.new_image_like(new_array.astype('uint8'))

    def __lt__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = this_array < other
        return self.new_image_like(new_array.astype('uint8'))

    def __le__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = this_array <= other
        return self.new_image_like(new_array.astype('uint8'))

    def __eq__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = this_array == other
        return self.new_image_like(new_array.astype('uint8'))

    def __ne__(self, other):
        this_array = self.numpy()

        if is_image(other):
            if not ants.image_physical_space_consistency(self, other):
                raise ValueError('images do not occupy same physical space')
            other = other.numpy()

        new_array = this_array != other
        return self.new_image_like(new_array.astype('uint8'))

    def __getitem__(self, idx):
        """Read voxels or a nonempty spatial region.

        Integer indices and slice starts must be nonnegative and in bounds.
        Slice stops are exclusive and may be negative relative to the end of
        the axis. Only steps of None or 1 are supported. Empty slices and
        bounds outside the image raise an error rather than being clipped.
        Use numpy() for the full NumPy indexing behavior.

        Spatial indexing of vector images selects every component. With
        fewer than two spatial dimensions remaining, the result is an
        independent NumPy array with components last: (components,) for a
        voxel or (selected_voxels, components) for a line. Otherwise the
        result is a multicomponent ANTsImage.

        A scalar ANTsImage mask selects voxels into a NumPy array. For vector
        images, the result has shape (selected_voxels, components), including
        when there is only one component or no voxels are selected.
        """
        if isinstance(idx, ANTsImage):
            if not ants.image_physical_space_consistency(self, idx):
                raise ValueError('images do not occupy same physical space')
            return self.numpy().__getitem__(idx.numpy().astype('bool'))

        if self.has_components:
            selected = [
                img[idx] for img in ants.split_channels(self)
            ]
            if isinstance(selected[0], ANTsImage):
                return ants.merge_channels(selected)
            return np.stack(selected, axis=-1)

        # convert idx to tuple if it is not, eg im[10] or im[10:20]
        if not isinstance(idx, tuple):
            idx = (idx,)

        shape = self.shape
        ndim = len(shape)

        if len(idx) > ndim:
            raise ValueError('Too many indices for image')
        if any(not isinstance(ti, slice) and not is_integer(ti) for ti in idx):
            raise TypeError('Image indices must be integers or slices')
        if len(idx) < ndim:
            # If not all dimensions are indexed, assume the rest are full slices
            # eg im[10] -> im[10, :, :]
            idx = idx + (slice(None),) * (ndim - len(idx))

        sizes = list(shape)
        starts = [0] * ndim
        for i, axis_size in enumerate(shape):
            ti = idx[i]
            if isinstance(ti, slice):
                for name, value in (('start', ti.start), ('stop', ti.stop), ('step', ti.step)):
                    if value is not None and not is_integer(value):
                        raise TypeError('Slice %s must be an integer or None (axis %i)' % (name, i))
                if ti.step is not None and ti.step != 1:
                    raise ValueError('Only unit-step slices are supported; use image.numpy() '
                                     'for strided or reversed slices')
                start = 0 if ti.start is None else int(ti.start)
                stop = axis_size if ti.stop is None else int(ti.stop)
                if start < 0:
                    raise IndexError('Negative slice starts are not supported; use image.numpy() '
                                     'for negative indexing')
                if stop < 0:
                    stop += axis_size
                if start > axis_size or stop < 0 or stop > axis_size:
                    raise IndexError('Slice bounds are out of bounds for axis %i with size %i; '
                                     'use image.numpy() for clipped slices' % (i, axis_size))
                if stop <= start:
                    raise ValueError('Empty slices are not supported (axis %i); '
                                     'use image.numpy() for empty slices' % i)
                starts[i] = start
                sizes[i] = stop - start

            elif is_integer(ti):
                if ti < 0:
                    raise IndexError('Negative image indices are not supported; use image.numpy() '
                                     'for negative indexing')
                if ti >= axis_size:
                    raise IndexError('Image index %i is out of bounds for axis %i with size %i'
                                     % (ti, i, axis_size))
                starts[i] = int(ti)
                sizes[i] = 0
                ndim -= 1

        if ndim < 2:
            return self.numpy().__getitem__(idx)

        libfn = get_lib_fn('getItem%i' % ndim)
        new_ptr = libfn(self.pointer, starts, sizes)
        new_image = from_pointer(new_ptr)
        return new_image

    def __setitem__(self, idx, value):
        arr = self.view()

        if is_image(value):
            value = value.numpy()

        if is_image(idx):
            if not ants.image_physical_space_consistency(self, idx):
                raise ValueError('images do not occupy same physical space')
            arr.__setitem__(idx.numpy().astype('bool'), value)
        else:
            arr.__setitem__(idx, value)


    def __iter__(self):
        # Do not allow iteration on ANTsImage. Builtin iteration, eg sum(), will generally be much slower
        # than using numpy methods. We need to explicitly disallow it to prevent breaking object state.
        raise TypeError("ANTsImage is not iterable. See docs for available functions, or use numpy.")


    def __repr__(self):
        if self.dimension == 3:
            s = 'ANTsImage ({})\n'.format(self.orientation)
        else:
            s = 'ANTsImage\n'
        s = s +\
            '\t {:<10} : {} ({})\n'.format('Pixel Type', self.pixeltype, self.dtype)+\
            '\t {:<10} : {}{}\n'.format('Components', self.components, ' (RGB)' if 'RGB' in self._libsuffix else '')+\
            '\t {:<10} : {}\n'.format('Dimensions', self.shape)+\
            '\t {:<10} : {}\n'.format('Spacing', tuple([round(s,4) for s in self.spacing]))+\
            '\t {:<10} : {}\n'.format('Origin', tuple([round(o,4) for o in self.origin]))+\
            '\t {:<10} : {}\n'.format('Direction', np.round(self.direction.flatten(),4))
        return s

    def __getstate__(self):
        """
        import ants
        import pickle
        import numpy as np
        from copy import deepcopy
        img = ants.image_read( ants.get_ants_data("r16"))
        img_pickled = pickle.dumps(img)
        img2 = pickle.loads(img_pickled)
        img3 = deepcopy(img)
        img += 10
        print(img.mean(), img3.mean())
        """
        return self.numpy(), self.origin, self.spacing, self.direction, self.has_components, self.is_rgb

    def __setstate__(self, state):
        data, origin, spacing, direction, has_components, is_rgb = state
        image = ants.from_numpy(np.copy(data), origin=origin, spacing=spacing, direction=direction, has_components=has_components, is_rgb=is_rgb)
        self.__dict__ = image.__dict__

def copy_image_info(reference, target):
    """
    Copy origin, direction, and spacing from one antsImage to another

    ANTsR function: `antsCopyImageInfo`

    Arguments
    ---------
    reference : ANTsImage
        Image to get values from.
    target  : ANTsImAGE
        Image to copy values to

    Returns
    -------
    ANTsImage
        Target image with reference header information
    """
    target.set_origin(reference.origin)
    target.set_direction(reference.direction)
    target.set_spacing(reference.spacing)
    return target


def set_origin(image, origin):
    """
    Set origin of ANTsImage

    ANTsR function: `antsSetOrigin`
    """
    image.set_origin(origin)

def get_origin(image):
    """
    Get origin of ANTsImage

    ANTsR function: `antsGetOrigin`
    """

    return image.origin

def set_direction(image, direction):
    """
    Set the image direction-cosine matrix, following ITK conventions.

    ANTsR function: `antsSetDirection`

    Arguments
    ---------
    image : ANTsImage
        Image whose direction matrix is updated.
    direction : numpy.ndarray or tuple or list
        Matrix with shape (image.dimension, image.dimension), supplied by
        rows. Column j contains the direction cosines of image axis j:
        direction[i, j] is the cosine of its angle with physical axis i
        (LPS order in 3D). Voxel spacing is applied separately:
        physical_point = image.origin + direction @ (index * image.spacing),
        with zero-based indices.

    Raises
    ------
    ValueError
        If direction has an unsupported type or incorrect matrix shape.
    """
    image.set_direction(direction)

def get_direction(image):
    """
    Get direction of ANTsImage

    ANTsR function: `antsGetDirection`
    """
    return image.direction

def set_spacing(image, spacing):
    """
    Set spacing of ANTsImage

    ANTsR function: `antsSetSpacing`
    """
    image.set_spacing(spacing)

def get_spacing(image):
    """
    Get spacing of ANTsImage

    ANTsR function: `antsGetSpacing`
    """
    return image.spacing


def is_image(object):
    return isinstance(object, ANTsImage)

def from_pointer(pointer):
    return ANTsImage(pointer)
