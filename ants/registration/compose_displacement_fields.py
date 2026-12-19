
__all__ = ['compose_displacement_fields']

import ants
from ants.internal import get_lib_fn


def compose_displacement_fields(displacement_field,
                                warping_field):
    """
    Compose displacement fields.

    Arguments
    ---------
    displacement_field : ANTsImage displacement field
        Displacement field with one component per spatial dimension.

    warping_field : ANTsImage displacement field
        Warping field on the same grid as displacement_field.

    Returns
    -------
    ANTsImage
        Composed float32 displacement field on the shared input grid.

    Raises
    ------
    ValueError
        If vector lengths are incorrect or the input grids differ.

    Notes
    -----
    Both fields must have the same size and index region, and matching origin,
    spacing, and direction within ITK's default numerical tolerances.
    For displacement field u and warping field v, the composition is
    v(x) + u(x + v(x)), evaluated in physical coordinates.

    For composition involving different grids or other transform types, use
    :func:`ants.apply_transforms` with transform filenames in transformlist,
    compose set to an output prefix, and a scalar fixed reference image defining
    the output grid. Supply displacement fields as transforms in transformlist,
    rather than as the moving image.

    Example
    -------
    >>> import ants
    """

    if displacement_field.dimension != warping_field.dimension:
        raise ValueError('Displacement and warping fields must have the same dimension.')

    libfn = get_lib_fn('composeDisplacementFieldsD%i' % displacement_field.dimension)

    if displacement_field.pixeltype != 'float':
        displacement_field = displacement_field.clone('float')
    if warping_field.pixeltype != 'float':
        warping_field = warping_field.clone('float')

    comp_field = libfn(displacement_field.pointer, warping_field.pointer)

    new_image = ants.from_pointer(comp_field).clone('float')
    return new_image


