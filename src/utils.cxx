
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/ndarray.h>
#include <string>

#include "itkMultiThreaderBase.h"

namespace nb = nanobind;
using namespace nb::literals;


void setGlobalDefaultNumberOfThreads(unsigned int numThreads)
{
    itk::MultiThreaderBase::SetGlobalDefaultNumberOfThreads(numThreads);
}

unsigned int getGlobalDefaultNumberOfThreads()
{
    return itk::MultiThreaderBase::GetGlobalDefaultNumberOfThreads();
}

void setGlobalMaximumNumberOfThreads(unsigned int numThreads)
{
    itk::MultiThreaderBase::SetGlobalMaximumNumberOfThreads(numThreads);
}

unsigned int getGlobalMaximumNumberOfThreads()
{
    return itk::MultiThreaderBase::GetGlobalMaximumNumberOfThreads();
}

void setGlobalDefaultThreader(std::string threaderString)
{
    itk::MultiThreaderBaseEnums::Threader val = itk::MultiThreaderBase::ThreaderTypeFromString(threaderString);
    itk::MultiThreaderBase::SetGlobalDefaultThreader(val);
}

std::string getGlobalDefaultThreader()
{
    itk::MultiThreaderBaseEnums::Threader val = itk::MultiThreaderBase::GetGlobalDefaultThreader();
    return itk::MultiThreaderBase::ThreaderTypeToString(val);
}

void local_utils(nb::module_ &m)
{
    m.def("setGlobalDefaultNumberOfThreads", &setGlobalDefaultNumberOfThreads);
    m.def("getGlobalDefaultNumberOfThreads", &getGlobalDefaultNumberOfThreads);

    m.def("setGlobalMaximumNumberOfThreads", &setGlobalMaximumNumberOfThreads);
    m.def("getGlobalMaximumNumberOfThreads", &getGlobalMaximumNumberOfThreads);

    m.def("setGlobalDefaultThreader", &setGlobalDefaultThreader);
    m.def("getGlobalDefaultThreader", &getGlobalDefaultThreader);
}
