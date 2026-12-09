

__all__ = ['symmetrize_image']

from tempfile import mktemp

import ants
from ants.decorators import image_method

@image_method
def symmetrize_image(image):
    """
    Use registration and reflection to make an image symmetric

    Start with an equally weighted average of the image and its reflection.
    For five iterations, register both inputs to the current template, average
    their warped intensities, and update the template by applying the negative
    mean of their composed forward displacement fields to that average.

    ANTsR function: N/A

    Arguments
    ---------
    image : ANTsImage
        image to make symmetric

    Returns
    -------
    ANTsImage

    Example
    -------
    >>> import ants
    >>> image = ants.image_read(ants.get_ants_data('r16'), pixeltype='float')
    >>> simage = ants.symmetrize_image(image)
    """
    imager = ants.reflect_image(image, axis=0)
    imageavg = imager * 0.5 + image * 0.5
    for i in range(5):
        w1 = ants.registration(imageavg, image, type_of_transform='SyN')
        w2 = ants.registration(imageavg, imager, type_of_transform='SyN')
        
        xavg = w1['warpedmovout']*0.5 + w2['warpedmovout']*0.5
        nada1 = ants.apply_transforms(imageavg, image, w1['fwdtransforms'], compose=w1['fwdtransforms'][0])
        nada2 = ants.apply_transforms(imageavg, imager, w2['fwdtransforms'], compose=w2['fwdtransforms'][0])

        wavg = (ants.image_read(nada1) + ants.image_read(nada2)) * (-0.5)
        wavgfn = mktemp(suffix='.nii.gz')
        ants.image_write(wavg, wavgfn)
        imageavg = ants.apply_transforms(imageavg, xavg, wavgfn)

    return imageavg


