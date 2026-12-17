__all__ = ["fit_bspline_displacement_field"]

import numpy as np

import ants
from ants.internal import get_lib_fn, is_integer


def fit_bspline_displacement_field(displacement_field=None,
                                   displacement_weight_image=None,
                                   displacement_origins=None,
                                   displacements=None,
                                   displacement_weights=None,
                                   origin=None,
                                   spacing=None,
                                   size=None,
                                   direction=None,
                                   number_of_fitting_levels=4,
                                   mesh_size=1,
                                   spline_order=3,
                                   enforce_stationary_boundary=True,
                                   estimate_inverse=False,
                                   rasterize_points=False,
                                   max_fraction_outside_domain=0.8):

    """
    Fit a b-spline object to a dense displacement field image and/or a set of points
    with associated displacements and smooths them using B-splines.  The inverse
    can also be estimated..  This is basically a wrapper for the ITK filter

    https://itk.org/Doxygen/html/classitk_1_1DisplacementFieldToBSplineImageFilter.html

    which, in turn is a wrapper for the ITK filter used for the function
    fit_bspline_object_to_scattered_data.

    ANTsR function: `fitBsplineToDisplacementField`

    Arguments
    ---------
    displacement_field : ANTs image
        Input displacement field.  Either this and/or the points must be specified.

    displacement_weight_image : ANTs image
        Input image defining weighting of the voxelwise displacements in the displacement_field.  I
        If None, defaults to identity weighting for each displacement.  Default = None.

    displacement_origins : 2-D numpy array
        Matrix (number_of_points x dimension) defining the origins of the input
        displacement points.  Default = None.

    displacements : 2-D numpy array
        Matrix (number_of_points x dimension) defining the displacements of the input
        displacement points.  Default = None.

    displacement_weights : 1-D numpy array
        Array defining the individual weighting of the corresponding scattered data value.
        Default = None meaning all values are weighted the same.

    origin : n-D tuple
        Defines the physical origin of the B-spline object.

    spacing : n-D tuple
        Defines the physical spacing of the B-spline object.

    size : n-D tuple
        Defines the size (length) of the B-spline object.  Note that the length of the
        B-spline object in dimension d is defined as
        spacing[d] * size[d]-1.

    direction : 2-D numpy array
        D x D direction-cosine matrix defining the physical orientation of the
        output domain, where D is the spatial dimension. Physical coordinates
        are origin + direction @ (index * spacing). If None, inherited from
        displacement_field. Required when displacement_field is not supplied.

    number_of_fitting_levels : integer
        Specifies the number of fitting levels.

    mesh_size : integer or n-D tuple of integers
        Number of mesh intervals along each axis at the initial fitting level.
        A scalar applies to every axis. The initial number of control points
        per axis is mesh_size + spline_order. Default = 1.

    spline_order : integer
        Spline order of the B-spline object.  Default = 3.

    enforce_stationary_boundary : boolean
        Ensure no displacements on the image boundary.  Default = True.

    estimate_inverse : boolean
        Estimate the inverse displacement field.  Default = False.

    rasterize_points : boolean
        Use nearest neighbor rasterization of points for estimating the
        field (potential speed-up when there are many points per voxel).
        Each point is snapped to its nearest voxel center, so points whose
        rounded voxel indices lie inside the domain are kept, even if they
        are up to half a voxel outside the first/last voxel centers. Only
        used when fitting scattered points without a dense
        displacement_field. Default = False.

    max_fraction_outside_domain : float
        Scattered points outside the B-spline domain are skipped. Without
        rasterization, the domain is the box spanned by the first and last
        voxel centers (continuous indices 0 to size-1); with
        rasterize_points=True, it is the voxel grid (rounded indices
        0 to size-1). When estimate_inverse=True, the displaced point
        (origin + displacement; voxel center + displacement when
        rasterizing) must also lie within continuous indices 0 to size-1.
        A UserWarning reports the skipped count / total point count. If
        the fraction of skipped points exceeds this value, ValueError is
        raised instead; without a dense displacement_field, ValueError is
        also raised if every point is skipped. Must be in [0, 1]; 0 makes
        any skipped point an error. Applies to scattered points both with
        and without a dense displacement_field. Default = 0.8.

    Returns
    -------
    ANTsImage
        Float32 vector displacement field on the specified output domain,
        with one component per spatial dimension.

    Example
    -------
    >>> import ants
    >>> import numpy as np
    >>> points = np.array([[-50, -50]])
    >>> deltas = np.array([[10, 10]])
    >>> bspline_field = ants.fit_bspline_displacement_field(
    ...   displacement_origins=points, displacements=deltas,
    ...   origin=[0.0, 0.0], spacing=[1.0, 1.0], size=[100, 100],
    ...   direction=np.array([[-1, 0], [0, -1]]),
    ...   number_of_fitting_levels=4, mesh_size=(1, 1))
    """

    if displacement_field is None and (displacement_origins is None or displacements is None):
        raise ValueError("Missing input.  Either a displacement field or input point set (origins + displacements) needs to be specified.")

    if displacement_field is None:
        if origin is None or spacing is None or size is None or direction is None:
            raise ValueError("If the displacement field is not specified, one must fully specify the input physical domain.")

    if displacement_field is not None and displacement_weight_image is None:
        displacement_weight_image = ants.make_image(displacement_field.shape, voxval=1,
            spacing=displacement_field.spacing, origin=displacement_field.origin,
            direction=displacement_field.direction, has_components=False, pixeltype='float')

    if displacement_field is not None:
        if origin is None:
            origin = displacement_field.origin
        if spacing is None:
            spacing = displacement_field.spacing
        if direction is None:
            direction = displacement_field.direction
        if size is None:
            size = displacement_field.shape

    dimensionality = None
    if displacement_field is not None:
        dimensionality = displacement_field.dimension
    else:
        dimensionality = displacement_origins.shape[1]
        if displacements.shape[1] != dimensionality:
            raise ValueError("Dimensionality between origins and displacements does not match.")

    if displacement_origins is not None:
        if displacement_weights is not None and (len(displacement_weights) != displacement_origins.shape[0]):
            raise ValueError("Length of displacement weights must match the number of displacement points.")

    if not 0.0 <= max_fraction_outside_domain <= 1.0:
        raise ValueError("max_fraction_outside_domain must be in [0, 1].")

    if is_integer(mesh_size) == False and len(mesh_size) != dimensionality:
        raise ValueError("Incorrect specification for mesh_size.")

    if origin is not None and len(origin) != dimensionality:
        raise ValueError("Origin is not of length dimensionality.")

    if spacing is not None and len(spacing) != dimensionality:
        raise ValueError("Spacing is not of length dimensionality.")

    if size is not None and len(size) != dimensionality:
        raise ValueError("Size is not of length dimensionality.")

    if direction is not None and np.shape(direction) != (dimensionality, dimensionality):
        raise ValueError("Direction is not of shape dimensionality x dimensionality.")

    # It would seem that pybind11 doesn't really play nicely when the
    # arguments are 'None'

    if origin is None:
        origin = np.empty(0)

    if spacing is None:
        spacing = np.empty(0)

    if size is None:
        size = np.empty(0)

    if direction is None:
        direction = np.empty((0, 0))

    if displacement_origins is None:
        displacement_origins = np.empty((0, 0))
        displacements = np.empty((0, 0))
        displacement_weights = np.empty(0)
    else:
        if displacement_weights is None:
            displacement_weights = np.repeat(1.0, displacement_origins.shape[0])

    number_of_control_points = list(np.array(mesh_size) + np.repeat(spline_order, dimensionality))

    bspline_field = None
    if displacement_field is not None:
        libfn = get_lib_fn("fitBsplineDisplacementFieldD%i" % (dimensionality))
        bspline_field = libfn(displacement_field.pointer, displacement_weight_image.pointer,
                              displacement_origins, displacements, displacement_weights,
                              origin, spacing, size, direction,
                              number_of_fitting_levels, number_of_control_points, spline_order,
                              enforce_stationary_boundary, estimate_inverse,
                              float(max_fraction_outside_domain))
    elif displacement_field is None and displacements is not None:
        libfn = get_lib_fn("fitBsplineDisplacementFieldToScatteredDataD%i" % (dimensionality))
        bspline_field = libfn(displacement_origins, displacements, displacement_weights,
                              origin, spacing, size, direction,
                              number_of_fitting_levels, number_of_control_points, spline_order,
                              enforce_stationary_boundary, estimate_inverse, rasterize_points,
                              float(max_fraction_outside_domain))


    bspline_displacement_field = ants.from_pointer(bspline_field).clone('float')
    return bspline_displacement_field
