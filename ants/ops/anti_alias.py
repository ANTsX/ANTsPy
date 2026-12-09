"""
Apply anti-alias filter on a binary ANTsImage
"""

__all__ = ['anti_alias']

import ants
import numpy as np
from ants.internal import get_lib_fn
from ants.decorators import image_method

@image_method
def anti_alias(image):
    """
    Estimate a smooth surface from a binary image using ITK's
    `AntiAliasBinaryImageFilter
    <https://docs.itk.org/projects/doxygen/en/stable/classitk_1_1AntiAliasBinaryImageFilter.html>`_.

    The lower input value is background and the higher value is foreground.
    They are mapped to 0 and 1 before filtering, preserving their ordering.
    
    ANTsR function: N/A

    Arguments
    ---------
    image : ANTsImage
        scalar 2D or 3D image containing exactly two distinct finite values.
        Both background and foreground must be present; constant images and
        images with more than two values raise ValueError.

    Returns
    -------
    ANTsImage
        Float level set image. Positive values are inside the foreground,
        negative values are outside, and the zero level set describes the
        estimated surface. This is not a binary mask or a probability image.

    Example
    -------
    >>> import ants
    >>> img = ants.image_read(ants.get_data('r16'))
    >>> mask = ants.get_mask(img)
    >>> mask_aa = ants.anti_alias(mask)
    >>> ants.plot(mask)
    >>> ants.plot(mask_aa)
    """
    if not ants.is_image(image):
        raise ValueError('image must be an ANTsImage')
    if image.has_components or image.dimension not in (2, 3):
        raise ValueError('image must be a scalar 2D or 3D ANTsImage')

    data = image.numpy()
    values = np.unique(data)
    if values.size != 2 or not np.all(np.isfinite(values)):
        raise ValueError('image must be binary with exactly two distinct finite values '
                         '(background and foreground must both be present)')
    image = image.new_image_like((data == values[1]).astype(np.uint8))

    libfn = get_lib_fn('antiAlias%s' % image._libsuffix)
    new_ptr = libfn(image.pointer)
    return ants.from_pointer(new_ptr)
