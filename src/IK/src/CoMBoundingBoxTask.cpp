/**
 * @file CoMBoundingBoxTask.cpp
 * @copyright 2026 Istituto Italiano di Tecnologia (IIT). This software may be modified and
 * distributed under the terms of the BSD-3-Clause license.
 */

#include <algorithm>
#include <vector>

#include <BipedalLocomotion/IK/CoMBoundingBoxTask.h>
#include <BipedalLocomotion/TextLogging/Logger.h>

#include <iDynTree/EigenHelpers.h>

using namespace BipedalLocomotion::ParametersHandler;
using namespace BipedalLocomotion::IK;

bool CoMBoundingBoxTask::setKinDyn(std::shared_ptr<iDynTree::KinDynComputations> kinDyn)
{
    if ((kinDyn == nullptr) || (!kinDyn->isValid()))
    {
        log()->error("[CoMBoundingBoxTask::setKinDyn] Invalid kinDyn object.");
        return false;
    }

    m_kinDyn = kinDyn;
    return true;
}

bool CoMBoundingBoxTask::setBoundingBox(Eigen::Ref<const Eigen::Vector3d> lowerBound,
                                        Eigen::Ref<const Eigen::Vector3d> upperBound)
{
    for (std::size_t i = 0; i < m_spaceDimension; i++)
    {
        if (m_mask[i] && lowerBound(i) + m_safetyMargin > upperBound(i) - m_safetyMargin)
        {
            log()->error("[CoMBoundingBoxTask::setBoundingBox] Along the axis {} the lower bound "
                         "({}) plus the safety margin ({}) is greater than the upper bound ({}) "
                         "minus the safety margin.",
                         i,
                         lowerBound(i),
                         m_safetyMargin,
                         upperBound(i));
            return false;
        }
    }

    m_lowerBound = lowerBound;
    m_upperBound = upperBound;
    return true;
}

bool CoMBoundingBoxTask::initialize(
    std::weak_ptr<const ParametersHandler::IParametersHandler> paramHandler)
{
    constexpr auto errorPrefix = "[CoMBoundingBoxTask::initialize]";

    m_isInitialized = false;

    if (m_kinDyn == nullptr || !m_kinDyn->isValid())
    {
        log()->error("{} KinDynComputations object is not valid.", errorPrefix);
        return false;
    }

    if (m_kinDyn->getFrameVelocityRepresentation()
        != iDynTree::FrameVelocityRepresentation::MIXED_REPRESENTATION)
    {
        log()->error("{} The task supports only quantities expressed in MIXED representation. "
                     "Please provide a KinDynComputations with Frame velocity representation set "
                     "to MIXED_REPRESENTATION.",
                     errorPrefix);
        return false;
    }

    auto ptr = paramHandler.lock();
    if (ptr == nullptr)
    {
        log()->error("{} The parameter handler is not valid.", errorPrefix);
        return false;
    }

    if (!ptr->getParameter("robot_velocity_variable_name", m_robotVelocityVariableName))
    {
        log()->error("{} Error while retrieving the robot velocity variable.", errorPrefix);
        return false;
    }

    if (!ptr->getParameter("sampling_time", m_samplingTime)
        || m_samplingTime <= std::chrono::nanoseconds::zero())
    {
        log()->error("{} Error while retrieving the 'sampling_time'. Please remember that must be "
                     "a positive number",
                     errorPrefix);
        return false;
    }

    if (!ptr->getParameter("klim", m_klim) || m_klim < 0 || m_klim > 1)
    {
        log()->error("{} Unable to get the 'klim' parameter or it is not in [0, 1].", errorPrefix);
        return false;
    }

    std::vector<bool> mask;
    if (ptr->getParameter("mask", mask))
    {
        if (mask.size() != m_spaceDimension)
        {
            log()->error("{} The 'mask' parameter must contain {} elements. Given: {}.",
                         errorPrefix,
                         m_spaceDimension,
                         mask.size());
            return false;
        }
        std::copy(mask.begin(), mask.end(), m_mask.begin());
    }
    m_numberOfConstrainedAxes = std::count(m_mask.begin(), m_mask.end(), true);
    if (m_numberOfConstrainedAxes == 0)
    {
        log()->error("{} The 'mask' parameter must enable at least one axis.", errorPrefix);
        return false;
    }

    m_safetyMargin = 0.0;
    if (ptr->getParameter("safety_margin", m_safetyMargin) && m_safetyMargin < 0)
    {
        log()->error("{} The 'safety_margin' parameter must be non-negative.", errorPrefix);
        return false;
    }

    Eigen::VectorXd lowerBound, upperBound;
    if (!ptr->getParameter("lower_bound", lowerBound)
        || !ptr->getParameter("upper_bound", upperBound)
        || lowerBound.size() != static_cast<Eigen::Index>(m_spaceDimension)
        || upperBound.size() != static_cast<Eigen::Index>(m_spaceDimension))
    {
        log()->error("{} Unable to get the 'lower_bound' and/or 'upper_bound' parameters. They "
                     "must contain {} elements.",
                     errorPrefix,
                     m_spaceDimension);
        return false;
    }

    if (!this->setBoundingBox(lowerBound, upperBound))
    {
        log()->error("{} Invalid bounding box.", errorPrefix);
        return false;
    }

    m_description = "CoM bounding box task";

    m_isInitialized = true;
    return true;
}

bool CoMBoundingBoxTask::setVariablesHandler(const System::VariablesHandler& variablesHandler)
{
    constexpr auto errorPrefix = "[CoMBoundingBoxTask::setVariablesHandler]";

    if (!m_isInitialized)
    {
        log()->error("{} The task is not initialized. Please call initialize method.", errorPrefix);
        return false;
    }

    if (!variablesHandler.getVariable(m_robotVelocityVariableName, m_robotVelocityVariable))
    {
        log()->error("{} Error while retrieving the robot velocity variable.", errorPrefix);
        return false;
    }

    if (m_robotVelocityVariable.size != m_kinDyn->getNrOfDegreesOfFreedom() + 6)
    {
        log()->error("{} The size of the robot velocity variable does not match with the one "
                     "stored in kinDynComputations object. Expected: {}. Given: {}",
                     errorPrefix,
                     m_kinDyn->getNrOfDegreesOfFreedom() + 6,
                     m_robotVelocityVariable.size);
        return false;
    }

    m_A.resize(this->size(), variablesHandler.getNumberOfVariables());
    m_A.setZero();
    m_b.resize(this->size());
    m_b.setZero();
    m_jacobian.resize(m_spaceDimension, m_robotVelocityVariable.size);

    return true;
}

bool CoMBoundingBoxTask::update()
{
    constexpr auto errorPrefix = "[CoMBoundingBoxTask::update]";

    m_isValid = false;

    if (!m_kinDyn->getCenterOfMassJacobian(m_jacobian))
    {
        log()->error("{} Unable to get the CoM Jacobian.", errorPrefix);
        return m_isValid;
    }

    const Eigen::Vector3d comPosition = iDynTree::toEigen(m_kinDyn->getCenterOfMassPosition());
    const double dT = std::chrono::duration<double>(m_samplingTime).count();
    const Eigen::Index n = m_numberOfConstrainedAxes;

    //      _      _           _                           _
    // A = |  J_com |      b = |  klim (p_+ - m - p_com) / dt  |
    //     | -J_com |          |  klim (p_com - p_- - m) / dt  |
    //     |_      _|          |_                             _|
    auto A = iDynTree::toEigen(this->subA(m_robotVelocityVariable));
    Eigen::Index index = 0;
    for (std::size_t i = 0; i < m_spaceDimension; i++)
    {
        if (!m_mask[i])
        {
            continue;
        }

        A.row(index) = m_jacobian.row(i);
        A.row(n + index) = -m_jacobian.row(i);
        m_b(index) = m_klim * (m_upperBound(i) - m_safetyMargin - comPosition(i)) / dT;
        m_b(n + index) = m_klim * (comPosition(i) - m_lowerBound(i) - m_safetyMargin) / dT;
        index++;
    }

    m_isValid = true;
    return m_isValid;
}

std::size_t CoMBoundingBoxTask::size() const
{
    return 2 * m_numberOfConstrainedAxes;
}

CoMBoundingBoxTask::Type CoMBoundingBoxTask::type() const
{
    return Type::inequality;
}

bool CoMBoundingBoxTask::isValid() const
{
    return m_isValid;
}
