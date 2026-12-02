/**
 * @file CoupledJointLimitsTaskTest.cpp
 * @copyright 2026 Istituto Italiano di Tecnologia (IIT). This software may be modified and
 * distributed under the terms of the BSD-3-Clause license.
 */

#include <chrono>

// Catch2
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

// BipedalLocomotion
#include <BipedalLocomotion/IK/CoupledJointLimitsTask.h>
#include <BipedalLocomotion/IK/JointTrackingTask.h>
#include <BipedalLocomotion/IK/QPFixedBaseInverseKinematics.h>
#include <BipedalLocomotion/ParametersHandler/StdImplementation.h>
#include <BipedalLocomotion/System/VariablesHandler.h>

#include <OsqpEigen/Constants.hpp>

#include <iDynTree/EigenHelpers.h>
#include <iDynTree/ModelTestUtils.h>

#include <Eigen/Dense>

using namespace BipedalLocomotion::ParametersHandler;
using namespace BipedalLocomotion::System;
using namespace BipedalLocomotion::IK;
using namespace std::chrono_literals;

namespace
{
constexpr auto robotVelocity = "robotVelocity";
constexpr std::chrono::nanoseconds dt = 10ms;

std::shared_ptr<iDynTree::KinDynComputations> createKinDyn(const iDynTree::Model& model)
{
    auto kinDyn = std::make_shared<iDynTree::KinDynComputations>();
    REQUIRE(kinDyn->setFrameVelocityRepresentation(
        iDynTree::FrameVelocityRepresentation::MIXED_REPRESENTATION));
    REQUIRE(kinDyn->loadRobotModel(model));
    return kinDyn;
}

void setJointPositions(std::shared_ptr<iDynTree::KinDynComputations> kinDyn,
                       const Eigen::VectorXd& jointPositions)
{
    const Eigen::Matrix4d basePose = Eigen::Matrix4d::Identity();
    const Eigen::Matrix<double, 6, 1> baseVelocity = Eigen::Matrix<double, 6, 1>::Zero();
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(jointPositions.size());
    const Eigen::Vector3d gravity(0, 0, -9.81);
    REQUIRE(kinDyn->setRobotState(basePose, jointPositions, baseVelocity, zero, gravity));
}

std::vector<std::string> getOneDofJoints(const iDynTree::Model& model)
{
    std::vector<std::string> joints;
    for (std::size_t i = 0; i < model.getNrOfJoints(); i++)
    {
        if (model.getJoint(i)->getNrOfDOFs() == 1)
        {
            joints.push_back(model.getJointName(i));
        }
    }
    REQUIRE(joints.size() >= 3);
    return joints;
}
} // namespace

TEST_CASE("Coupled Joint Limits task")
{
    const iDynTree::Model model = iDynTree::getRandomModel(20);
    auto kinDyn = createKinDyn(model);
    const std::size_t dofs = model.getNrOfDOFs();

    const auto dofOf = [&model](const std::string& name) {
        return static_cast<Eigen::Index>(model.getJoint(model.getJointIndex(name))->getDOFsOffset());
    };

    const auto oneDofJoints = getOneDofJoints(model);
    const std::string jointA = oneDofJoints[0];
    const std::string jointB = oneDofJoints[1];
    const std::string jointC = oneDofJoints[2];

    Eigen::VectorXd jointPositions = Eigen::VectorXd::Random(dofs);
    setJointPositions(kinDyn, jointPositions);

    auto handler = std::make_shared<StdImplementation>();
    handler->setParameter("robot_velocity_variable_name", robotVelocity);
    handler->setParameter("sampling_time", dt);
    // jointA appears twice to check that the coefficients are summed
    handler->setParameter("joints_list", std::vector<std::string>{jointA, jointB, jointC, jointA});
    handler->setParameter("constraints_list", std::vector<std::string>{"SUM", "DIFF"});

    // two-sided constraint: -0.5 <= 2 * qA + qB <= 0.3  (2 = 1 + 1 from the duplicate jointA)
    auto sumGroup = std::make_shared<StdImplementation>();
    sumGroup->setParameter("coefficients", Eigen::Vector4d(1.0, 1.0, 0.0, 1.0));
    sumGroup->setParameter("lower_limit", -0.5);
    sumGroup->setParameter("upper_limit", 0.3);
    sumGroup->setParameter("klim", 0.5);
    handler->setGroup("SUM", sumGroup);

    // one-sided constraint: qB - qC <= 0.1
    auto diffGroup = std::make_shared<StdImplementation>();
    diffGroup->setParameter("coefficients", Eigen::Vector4d(0.0, 1.0, -1.0, 0.0));
    diffGroup->setParameter("upper_limit", 0.1);
    diffGroup->setParameter("klim", 0.8);
    handler->setGroup("DIFF", diffGroup);

    VariablesHandler variablesHandler;
    variablesHandler.addVariable("dummy1", 10);
    variablesHandler.addVariable(robotVelocity, dofs + 6);
    variablesHandler.addVariable("dummy2", 5);

    CoupledJointLimitsTask task;
    REQUIRE(task.setKinDyn(kinDyn));
    REQUIRE(task.initialize(handler));
    REQUIRE(task.setVariablesHandler(variablesHandler));
    REQUIRE(task.size() == 4);
    REQUIRE(task.type() == CoupledJointLimitsTask::Type::inequality);

    REQUIRE(task.update());
    REQUIRE(task.isValid());

    Eigen::MatrixXd expectedC = Eigen::MatrixXd::Zero(2, dofs);
    expectedC(0, dofOf(jointA)) = 2.0;
    expectedC(0, dofOf(jointB)) = 1.0;
    expectedC(1, dofOf(jointB)) = 1.0;
    expectedC(1, dofOf(jointC)) = -1.0;

    Eigen::MatrixXd expectedA = Eigen::MatrixXd::Zero(4, variablesHandler.getNumberOfVariables());
    const auto robotVelocityOffset = variablesHandler.getVariable(robotVelocity).offset;
    expectedA.block(0, robotVelocityOffset + 6, 2, dofs) = expectedC;
    expectedA.block(2, robotVelocityOffset + 6, 2, dofs) = -expectedC;
    REQUIRE(task.getA().isApprox(expectedA));

    const double dtSeconds = std::chrono::duration<double>(dt).count();
    const Eigen::Vector2d value = expectedC * jointPositions;
    Eigen::Ref<const Eigen::VectorXd> b = task.getB();
    REQUIRE(b(0) == Catch::Approx(0.5 * (0.3 - value(0)) / dtSeconds));
    REQUIRE(b(1) == Catch::Approx(0.8 * (0.1 - value(1)) / dtSeconds));
    REQUIRE(b(2) == Catch::Approx(0.5 * (value(0) + 0.5) / dtSeconds));
    REQUIRE(b(3) == OsqpEigen::INFTY);

    SECTION("Invalid configurations")
    {
        CoupledJointLimitsTask invalidTask;
        REQUIRE(invalidTask.setKinDyn(kinDyn));

        diffGroup->setParameter("coefficients", Eigen::Vector3d(0.0, 1.0, -1.0));
        REQUIRE_FALSE(invalidTask.initialize(handler));
        diffGroup->setParameter("coefficients", Eigen::Vector4d(0.0, 1.0, -1.0, 0.0));

        diffGroup->setParameter("lower_limit", 0.2);
        REQUIRE_FALSE(invalidTask.initialize(handler));
        diffGroup->setParameter("lower_limit", -0.2);
        REQUIRE(invalidTask.initialize(handler));

        handler->setParameter("joints_list",
                              std::vector<std::string>{jointA, jointB, "not_a_joint", jointA});
        REQUIRE_FALSE(invalidTask.initialize(handler));
    }
}

TEST_CASE("Coupled Joint Limits task in QP IK")
{
    iDynTree::Model model = iDynTree::getRandomModel(20);
    for (std::size_t i = 0; i < model.getNrOfJoints(); i++)
    {
        model.getJoint(i)->enablePosLimits(false);
    }
    auto kinDyn = createKinDyn(model);
    const std::size_t dofs = model.getNrOfDOFs();

    const auto oneDofJoints = getOneDofJoints(model);
    const std::string jointA = oneDofJoints[0];
    const std::string jointB = oneDofJoints[1];
    const auto dofOf = [&model](const std::string& name) {
        return static_cast<Eigen::Index>(model.getJoint(model.getJointIndex(name))->getDOFsOffset());
    };
    const Eigen::Index dofA = dofOf(jointA);
    const Eigen::Index dofB = dofOf(jointB);

    Eigen::VectorXd jointPositions = Eigen::VectorXd::Zero(dofs);
    setJointPositions(kinDyn, jointPositions);

    constexpr double upperLimit = 0.4;
    constexpr double lowerLimit = -0.2;

    auto handler = std::make_shared<StdImplementation>();
    handler->setParameter("robot_velocity_variable_name", robotVelocity);
    handler->setParameter("verbosity", false);

    auto coupledGroup = std::make_shared<StdImplementation>();
    coupledGroup->setParameter("robot_velocity_variable_name", robotVelocity);
    coupledGroup->setParameter("sampling_time", dt);
    coupledGroup->setParameter("joints_list", std::vector<std::string>{jointA, jointB});
    coupledGroup->setParameter("constraints_list", std::vector<std::string>{"COUPLING"});
    auto couplingGroup = std::make_shared<StdImplementation>();
    couplingGroup->setParameter("coefficients", Eigen::Vector2d(1.0, 1.0));
    couplingGroup->setParameter("lower_limit", lowerLimit);
    couplingGroup->setParameter("upper_limit", upperLimit);
    couplingGroup->setParameter("klim", 0.5);
    coupledGroup->setGroup("COUPLING", couplingGroup);

    auto trackingGroup = std::make_shared<StdImplementation>();
    trackingGroup->setParameter("robot_velocity_variable_name", robotVelocity);
    trackingGroup->setParameter("kp", Eigen::VectorXd::Constant(dofs, 5.0).eval());

    auto ik = std::make_shared<QPFixedBaseInverseKinematics>();
    REQUIRE(ik->setKinDyn(kinDyn));
    REQUIRE(ik->initialize(handler));

    auto coupledTask = std::make_shared<CoupledJointLimitsTask>();
    REQUIRE(coupledTask->setKinDyn(kinDyn));
    REQUIRE(coupledTask->initialize(coupledGroup));
    REQUIRE(ik->addTask(coupledTask, "coupled_limits", 0));

    auto trackingTask = std::make_shared<JointTrackingTask>();
    REQUIRE(trackingTask->setKinDyn(kinDyn));
    REQUIRE(trackingTask->initialize(trackingGroup));
    REQUIRE(ik->addTask(trackingTask, "tracking", 1, Eigen::VectorXd::Ones(dofs)));

    VariablesHandler variables;
    variables.addVariable(robotVelocity, dofs + 6);
    REQUIRE(ik->finalize(variables));

    // each joint alone is within the coupled bound, but their sum is not
    Eigen::VectorXd desired = Eigen::VectorXd::Zero(dofs);
    desired(dofA) = 0.35;
    desired(dofB) = 0.35;
    REQUIRE(trackingTask->setSetPoint(desired));

    const double dtSeconds = std::chrono::duration<double>(dt).count();
    for (int i = 0; i < 1000; i++)
    {
        REQUIRE(ik->advance());
        REQUIRE(ik->isOutputValid());
        jointPositions += dtSeconds * ik->getOutput().jointVelocity;
        setJointPositions(kinDyn, jointPositions);

        const double coupledValue = jointPositions(dofA) + jointPositions(dofB);
        REQUIRE(coupledValue <= upperLimit + 1e-4);
        REQUIRE(coupledValue >= lowerLimit - 1e-4);
    }

    // the solution saturates on the coupled limit
    REQUIRE(jointPositions(dofA) + jointPositions(dofB) == Catch::Approx(upperLimit).margin(1e-3));
    REQUIRE(jointPositions(dofA) == Catch::Approx(upperLimit / 2).margin(1e-3));
}
