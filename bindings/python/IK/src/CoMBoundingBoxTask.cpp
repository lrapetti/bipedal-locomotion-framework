/**
 * @file CoMBoundingBoxTask.cpp
 * @copyright 2026 Istituto Italiano di Tecnologia (IIT). This software may be modified and
 * distributed under the terms of the BSD-3-Clause license.
 */

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <BipedalLocomotion/IK/IKLinearTask.h>
#include <BipedalLocomotion/IK/CoMBoundingBoxTask.h>

#include <BipedalLocomotion/bindings/IK/CoMBoundingBoxTask.h>
#include <BipedalLocomotion/bindings/System/LinearTask.h>

namespace BipedalLocomotion
{
namespace bindings
{
namespace IK
{

void CreateCoMBoundingBoxTask(pybind11::module& module)
{
    namespace py = ::pybind11;
    using namespace BipedalLocomotion::IK;

    py::class_<CoMBoundingBoxTask, std::shared_ptr<CoMBoundingBoxTask>, IKLinearTask>( //
        module,
        "CoMBoundingBoxTask")
        .def(py::init())
        .def("set_bounding_box",
             &CoMBoundingBoxTask::setBoundingBox,
             py::arg("lower_bound"),
             py::arg("upper_bound"));
}

} // namespace IK
} // namespace bindings
} // namespace BipedalLocomotion
