#ifndef __bsplinePointsInDomain_h
#define __bsplinePointsInDomain_h

// Helpers shared by the B-spline displacement field fitting functions for
// handling scattered points that lie outside the B-spline domain.

#include <nanobind/nanobind.h>

#include <sstream>
#include <stdexcept>
#include <string>

// Returns true if the physical point lies within the parametric domain of the
// B-spline defined on domainImage's geometry, i.e., continuous indices in
// [start, start + size - 1] along each axis. Points outside this range are
// either silently dropped by itk::DisplacementFieldToBSplineImageFilter (more
// than half a voxel outside) or make itk::BSplineScatteredDataPointSetToImageFilter
// throw (within half a voxel). NaN coordinates count as outside.
template <typename TImage, typename TPoint>
bool isInsideBSplineParametricDomain( const TImage * domainImage, const TPoint & point )
{
  // Tolerance (in voxels) for round-off at the domain edges; smaller than the
  // tolerance used by itk::BSplineScatteredDataPointSetToImageFilter, so an
  // accepted point never triggers its out-of-domain exception.
  constexpr double edgeTolerance = 1e-4;

  const auto cidx = domainImage->template TransformPhysicalPointToContinuousIndex<double>( point );
  const auto region = domainImage->GetLargestPossibleRegion();
  for( unsigned int d = 0; d < TImage::ImageDimension; d++ )
    {
    const double lower = static_cast<double>( region.GetIndex()[d] );
    const double upper = lower + static_cast<double>( region.GetSize()[d] ) - 1.0;
    if( !( cidx[d] >= lower - edgeTolerance && cidx[d] <= upper + edgeTolerance ) )
      {
      return false;
      }
    }
  return true;
}

// Report scattered points that were skipped because they lie outside the
// B-spline domain. Raises ValueError (std::invalid_argument) if the skipped
// fraction exceeds maxFractionOutsideDomain, or if every point was skipped and
// requireAnyInside is true; otherwise emits a Python UserWarning attributed to
// the caller of the Python wrapper. Requires the GIL.
inline void reportPointsOutsideDomain( unsigned int numberOfSkippedPoints,
                                       unsigned int numberOfPoints,
                                       double maxFractionOutsideDomain,
                                       bool requireAnyInside = true )
{
  if( numberOfSkippedPoints == 0 )
    {
    return;
    }
  std::ostringstream message;
  message << "Skipped " << numberOfSkippedPoints << " / " << numberOfPoints
          << " scattered points outside the B-spline domain.";
  if( static_cast<double>( numberOfSkippedPoints ) >
      maxFractionOutsideDomain * static_cast<double>( numberOfPoints ) )
    {
    message << " More than " << 100.0 * maxFractionOutsideDomain
            << "% of points are outside the domain (max_fraction_outside_domain = "
            << maxFractionOutsideDomain << ").";
    throw std::invalid_argument( message.str() );
    }
  if( requireAnyInside && numberOfSkippedPoints == numberOfPoints )
    {
    message << " All points are outside the domain.";
    throw std::invalid_argument( message.str() );
    }
  // stacklevel 2: the C++ function is called from the Python wrapper, so this
  // points the warning at the user's call of the wrapper.
  if( PyErr_WarnEx( PyExc_UserWarning, message.str().c_str(), 2 ) < 0 )
    {
    throw nanobind::python_error();
    }
}

#endif
