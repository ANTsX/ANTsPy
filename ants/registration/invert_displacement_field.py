
__all__ = ['invert_displacement_field']

import ants
from ants.internal import get_lib_fn


def invert_displacement_field(displacement_field, 
                              inverse_field_initial_estimate, 
                              maximum_number_of_iterations=20, 
                              mean_error_tolerance_threshold=0.001, 
                              max_error_tolerance_threshold=0.1,
                              enforce_boundary_condition=True):
    """
    Invert displacement field.

    Arguments
    ---------
    displacement_field : ANTsImage displacement field
        displacement field

    inverse_field_initial_estimate : ANTsImage displacement field
        Initial guess on the same grid as displacement_field. Both fields must
        have one component per spatial dimension, the same size and index region,
        and matching origin, spacing, and direction within ITK's default
        numerical tolerances.

    maximum_number_of_iterations : integer
        number of iterations

    mean_error_tolerance_threshold : float
        mean error tolerance threshold

    max_error_tolerance_threshold : float
        max error tolerance threshold

    enforce_boundary_condition : bool
        enforce stationary boundary condition

    Raises
    ------
    ValueError
        If vector lengths are incorrect or the input grids differ.


    Example
    -------
    >>> import ants
    """

    if displacement_field.dimension != inverse_field_initial_estimate.dimension:
        raise ValueError('Displacement field and inverse estimate must have the same dimension.')

    libfn = get_lib_fn('invertDisplacementFieldD%i' % displacement_field.dimension)
    inverse_field = libfn(displacement_field.pointer, inverse_field_initial_estimate.pointer, 
        maximum_number_of_iterations, mean_error_tolerance_threshold, 
        max_error_tolerance_threshold, enforce_boundary_condition)

    new_image = ants.from_pointer(inverse_field).clone('float')
    return new_image


