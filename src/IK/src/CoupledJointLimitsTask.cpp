/**
 * @file CoupledJointLimitsTask.cpp
 * @copyright 2026 Istituto Italiano di Tecnologia (IIT). This software may be modified and
 * distributed under the terms of the BSD-3-Clause license.
 */

#include <OsqpEigen/Constants.hpp>

#include <BipedalLocomotion/IK/CoupledJointLimitsTask.h>
#include <BipedalLocomotion/TextLogging/Logger.h>

#include <iDynTree/EigenHelpers.h>
#include <iDynTree/Model.h>

using namespace BipedalLocomotion::ParametersHandler;
using namespace BipedalLocomotion::IK;

bool CoupledJointLimitsTask::setKinDyn(std::shared_ptr<iDynTree::KinDynComputations> kinDyn)
{
    if ((kinDyn == nullptr) || (!kinDyn->isValid()))
    {
        log()->error("[CoupledJointLimitsTask::setKinDyn] Invalid kinDyn object.");
        return false;
    }

    m_kinDyn = kinDyn;
    return true;
}

bool CoupledJointLimitsTask::initialize(
    std::weak_ptr<const ParametersHandler::IParametersHandler> paramHandler)
{
    constexpr auto errorPrefix = "[CoupledJointLimitsTask::initialize]";

    m_isInitialized = false;

    if (m_kinDyn == nullptr || !m_kinDyn->isValid())
    {
        log()->error("{} KinDynComputations object is not valid.", errorPrefix);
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

    std::vector<std::string> jointsList;
    if (!ptr->getParameter("joints_list", jointsList) || jointsList.empty())
    {
        log()->error("{} Error while retrieving the 'joints_list' parameter. It must be a non "
                     "empty list of joint names.",
                     errorPrefix);
        return false;
    }

    // map each joint of the list into the index of the DoF in the kinDyn joint vector
    const iDynTree::Model& model = m_kinDyn->model();
    std::vector<Eigen::Index> dofIndices;
    for (const auto& jointName : jointsList)
    {
        const iDynTree::JointIndex jointIndex = model.getJointIndex(jointName);
        if (jointIndex == iDynTree::JOINT_INVALID_INDEX)
        {
            log()->error("{} The joint '{}' is not in the model.", errorPrefix, jointName);
            return false;
        }

        iDynTree::IJointConstPtr joint = model.getJoint(jointIndex);
        if (joint->getNrOfDOFs() != 1)
        {
            log()->error("{} The joint '{}' has {} DoFs. Only joints with one DoF are supported.",
                         errorPrefix,
                         jointName,
                         joint->getNrOfDOFs());
            return false;
        }
        dofIndices.push_back(joint->getDOFsOffset());
    }

    std::vector<std::string> constraintsList;
    if (!ptr->getParameter("constraints_list", constraintsList) || constraintsList.empty())
    {
        log()->error("{} Error while retrieving the 'constraints_list' parameter. It must be a "
                     "non empty list of group names.",
                     errorPrefix);
        return false;
    }

    m_constraints.clear();
    for (const auto& constraintName : constraintsList)
    {
        auto group = ptr->getGroup(constraintName).lock();
        if (group == nullptr)
        {
            log()->error("{} Unable to find the group named '{}'.", errorPrefix, constraintName);
            return false;
        }

        Eigen::VectorXd coefficients;
        if (!group->getParameter("coefficients", coefficients)
            || coefficients.size() != static_cast<Eigen::Index>(jointsList.size()))
        {
            log()->error("{} [Constraint: '{}'] Unable to get the 'coefficients' parameter or its "
                         "size is different from the size of 'joints_list' ({}).",
                         errorPrefix,
                         constraintName,
                         jointsList.size());
            return false;
        }

        Constraint constraint;
        constraint.name = constraintName;
        constraint.coefficients = Eigen::VectorXd::Zero(m_kinDyn->getNrOfDegreesOfFreedom());
        for (std::size_t i = 0; i < dofIndices.size(); i++)
        {
            constraint.coefficients(dofIndices[i]) += coefficients(i);
        }

        const bool hasLower = group->getParameter("lower_limit", constraint.lowerBound);
        const bool hasUpper = group->getParameter("upper_limit", constraint.upperBound);
        if (!hasLower && !hasUpper)
        {
            log()->error("{} [Constraint: '{}'] At least one between 'lower_limit' and "
                         "'upper_limit' must be provided.",
                         errorPrefix,
                         constraintName);
            return false;
        }
        if (!hasLower)
        {
            constraint.lowerBound = -OsqpEigen::INFTY;
        }
        if (!hasUpper)
        {
            constraint.upperBound = OsqpEigen::INFTY;
        }
        if (constraint.lowerBound > constraint.upperBound)
        {
            log()->error("{} [Constraint: '{}'] 'lower_limit' ({}) is greater than "
                         "'upper_limit' ({}).",
                         errorPrefix,
                         constraintName,
                         constraint.lowerBound,
                         constraint.upperBound);
            return false;
        }

        if (!group->getParameter("klim", constraint.klim) || constraint.klim < 0
            || constraint.klim > 1)
        {
            log()->error("{} [Constraint: '{}'] Unable to get the 'klim' parameter or it is not in "
                         "[0, 1].",
                         errorPrefix,
                         constraintName);
            return false;
        }

        m_constraints.push_back(std::move(constraint));
    }

    m_description = "Coupled joint limits task";
    m_jointPosition = Eigen::VectorXd::Zero(m_kinDyn->getNrOfDegreesOfFreedom());

    m_isInitialized = true;
    return true;
}

bool CoupledJointLimitsTask::setVariablesHandler(const System::VariablesHandler& variablesHandler)
{
    constexpr auto errorPrefix = "[CoupledJointLimitsTask::setVariablesHandler]";

    if (!m_isInitialized)
    {
        log()->error("{} The task is not initialized. Please call initialize method.", errorPrefix);
        return false;
    }

    System::VariablesHandler::VariableDescription robotVelocityVariable;
    if (!variablesHandler.getVariable(m_robotVelocityVariableName, robotVelocityVariable))
    {
        log()->error("{} Error while retrieving the robot velocity variable.", errorPrefix);
        return false;
    }

    const std::size_t dofs = m_kinDyn->getNrOfDegreesOfFreedom();
    if (robotVelocityVariable.size != dofs + 6)
    {
        log()->error("{} The size of the robot velocity variable does not match with the one "
                     "stored in kinDynComputations object. Expected: {}. Given: {}",
                     errorPrefix,
                     dofs + 6,
                     robotVelocityVariable.size);
        return false;
    }

    const Eigen::Index numberOfConstraints = m_constraints.size();

    m_A.resize(2 * numberOfConstraints, variablesHandler.getNumberOfVariables());
    m_A.setZero();
    m_b.resize(2 * numberOfConstraints);
    m_b.setConstant(OsqpEigen::INFTY);

    //      _          _
    // A = | 0_{mx6}  C |
    //     | 0_{mx6} -C |
    //     |_          _|
    auto A = iDynTree::toEigen(this->subA(robotVelocityVariable));
    for (Eigen::Index i = 0; i < numberOfConstraints; i++)
    {
        A.row(i).tail(dofs) = m_constraints[i].coefficients.transpose();
        A.row(numberOfConstraints + i).tail(dofs) = -m_constraints[i].coefficients.transpose();
    }

    return true;
}

bool CoupledJointLimitsTask::update()
{
    constexpr auto errorPrefix = "[CoupledJointLimitsTask::update]";

    m_isValid = false;

    if (!m_kinDyn->getJointPos(m_jointPosition))
    {
        log()->error("{} Unable to get the joint position.", errorPrefix);
        return m_isValid;
    }

    const double dT = std::chrono::duration<double>(m_samplingTime).count();
    const Eigen::Index numberOfConstraints = m_constraints.size();

    for (Eigen::Index i = 0; i < numberOfConstraints; i++)
    {
        const Constraint& constraint = m_constraints[i];
        const double value = constraint.coefficients.dot(m_jointPosition);

        m_b(i) = (constraint.upperBound == OsqpEigen::INFTY)
                     ? OsqpEigen::INFTY
                     : constraint.klim * (constraint.upperBound - value) / dT;

        m_b(numberOfConstraints + i) = (constraint.lowerBound == -OsqpEigen::INFTY)
                                           ? OsqpEigen::INFTY
                                           : constraint.klim * (value - constraint.lowerBound) / dT;
    }

    m_isValid = true;
    return m_isValid;
}

std::size_t CoupledJointLimitsTask::size() const
{
    return 2 * m_constraints.size();
}

CoupledJointLimitsTask::Type CoupledJointLimitsTask::type() const
{
    return Type::inequality;
}

bool CoupledJointLimitsTask::isValid() const
{
    return m_isValid;
}
