/**
 * @file CoMBoundingBoxTaskTest.cpp
 * @copyright 2026 Istituto Italiano di Tecnologia (IIT). This software may be modified and
 * distributed under the terms of the BSD-3-Clause license.
 */

#include <chrono>

// Catch2
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

// BipedalLocomotion
#include <BipedalLocomotion/IK/CoMBoundingBoxTask.h>
#include <BipedalLocomotion/IK/JointTrackingTask.h>
#include <BipedalLocomotion/IK/QPFixedBaseInverseKinematics.h>
#include <BipedalLocomotion/ParametersHandler/StdImplementation.h>
#include <BipedalLocomotion/System/VariablesHandler.h>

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

void setJointPositions(std::shared_ptr<iDynTree::KinDynComputations> kinDyn,
                       const Eigen::VectorXd& jointPositions)
{
    const Eigen::Matrix4d basePose = Eigen::Matrix4d::Identity();
    const Eigen::Matrix<double, 6, 1> baseVelocity = Eigen::Matrix<double, 6, 1>::Zero();
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(jointPositions.size());
    const Eigen::Vector3d gravity(0, 0, -9.81);
    REQUIRE(kinDyn->setRobotState(basePose, jointPositions, baseVelocity, zero, gravity));
}

std::shared_ptr<iDynTree::KinDynComputations> createKinDyn(std::size_t numberOfJoints)
{
    auto kinDyn = std::make_shared<iDynTree::KinDynComputations>();
    REQUIRE(kinDyn->setFrameVelocityRepresentation(
        iDynTree::FrameVelocityRepresentation::MIXED_REPRESENTATION));
    REQUIRE(kinDyn->loadRobotModel(iDynTree::getRandomModel(numberOfJoints)));
    return kinDyn;
}
} // namespace

TEST_CASE("CoM bounding box task")
{
    auto kinDyn = createKinDyn(15);
    const std::size_t dofs = kinDyn->getNrOfDegreesOfFreedom();

    const Eigen::VectorXd jointPositions = Eigen::VectorXd::Random(dofs);
    setJointPositions(kinDyn, jointPositions);
    const Eigen::Vector3d com = iDynTree::toEigen(kinDyn->getCenterOfMassPosition());

    const Eigen::Vector3d lowerBound = com - Eigen::Vector3d(0.1, 0.2, 0.3);
    const Eigen::Vector3d upperBound = com + Eigen::Vector3d(0.4, 0.5, 0.6);
    constexpr double klim = 0.5;
    const double dtSeconds = std::chrono::duration<double>(dt).count();

    auto handler = std::make_shared<StdImplementation>();
    handler->setParameter("robot_velocity_variable_name", robotVelocity);
    handler->setParameter("sampling_time", dt);
    handler->setParameter("klim", klim);
    handler->setParameter("lower_bound", Eigen::VectorXd(lowerBound));
    handler->setParameter("upper_bound", Eigen::VectorXd(upperBound));
    // only x and z are constrained
    handler->setParameter("mask", std::vector<bool>{true, false, true});

    VariablesHandler variablesHandler;
    variablesHandler.addVariable("dummy1", 10);
    variablesHandler.addVariable(robotVelocity, dofs + 6);
    variablesHandler.addVariable("dummy2", 5);

    CoMBoundingBoxTask task;
    REQUIRE(task.setKinDyn(kinDyn));
    REQUIRE(task.initialize(handler));
    REQUIRE(task.setVariablesHandler(variablesHandler));
    REQUIRE(task.size() == 4);
    REQUIRE(task.type() == CoMBoundingBoxTask::Type::inequality);

    REQUIRE(task.update());
    REQUIRE(task.isValid());

    Eigen::MatrixXd jacobian(3, dofs + 6);
    REQUIRE(kinDyn->getCenterOfMassJacobian(jacobian));

    const auto offset = variablesHandler.getVariable(robotVelocity).offset;
    Eigen::MatrixXd expectedA = Eigen::MatrixXd::Zero(4, variablesHandler.getNumberOfVariables());
    expectedA.block(0, offset, 1, dofs + 6) = jacobian.row(0);
    expectedA.block(1, offset, 1, dofs + 6) = jacobian.row(2);
    expectedA.block(2, offset, 1, dofs + 6) = -jacobian.row(0);
    expectedA.block(3, offset, 1, dofs + 6) = -jacobian.row(2);
    REQUIRE(task.getA().isApprox(expectedA));

    Eigen::Vector4d expectedB;
    expectedB << klim * 0.4 / dtSeconds, klim * 0.6 / dtSeconds, //
        klim * 0.1 / dtSeconds, klim * 0.3 / dtSeconds;
    REQUIRE(task.getB().isApprox(expectedB));

    SECTION("Update the bounding box at runtime")
    {
        REQUIRE(task.setBoundingBox(com - Eigen::Vector3d::Constant(0.2),
                                    com + Eigen::Vector3d::Constant(0.2)));
        REQUIRE(task.update());
        REQUIRE(task.getB().isApprox(Eigen::Vector4d::Constant(klim * 0.2 / dtSeconds)));

        // the y-axis is not constrained, so an inverted box along y is accepted
        REQUIRE(task.setBoundingBox(Eigen::Vector3d(-1, 1, -1), Eigen::Vector3d(1, -1, 1)));
        REQUIRE_FALSE(task.setBoundingBox(Eigen::Vector3d(1, -1, -1), Eigen::Vector3d(-1, 1, 1)));
    }

    SECTION("Safety margin")
    {
        constexpr double margin = 0.05;
        handler->setParameter("safety_margin", margin);
        CoMBoundingBoxTask marginTask;
        REQUIRE(marginTask.setKinDyn(kinDyn));
        REQUIRE(marginTask.initialize(handler));
        REQUIRE(marginTask.setVariablesHandler(variablesHandler));
        REQUIRE(marginTask.update());

        Eigen::Vector4d expectedMarginB;
        expectedMarginB << klim * (0.4 - margin) / dtSeconds, klim * (0.6 - margin) / dtSeconds,
            klim * (0.1 - margin) / dtSeconds, klim * (0.3 - margin) / dtSeconds;
        REQUIRE(marginTask.getB().isApprox(expectedMarginB));

        // a box 0.08 wide cannot host two margins of 0.05
        REQUIRE_FALSE(marginTask.setBoundingBox(com - Eigen::Vector3d::Constant(0.04),
                                                com + Eigen::Vector3d::Constant(0.04)));
        REQUIRE(marginTask.setBoundingBox(com - Eigen::Vector3d::Constant(0.06),
                                          com + Eigen::Vector3d::Constant(0.06)));

        handler->setParameter("safety_margin", -0.01);
        REQUIRE_FALSE(marginTask.initialize(handler));
        // the box along x is 0.5 wide, so it cannot host two margins of 0.3
        handler->setParameter("safety_margin", 0.3);
        REQUIRE_FALSE(marginTask.initialize(handler));
    }

    SECTION("Invalid configurations")
    {
        CoMBoundingBoxTask invalidTask;
        REQUIRE(invalidTask.setKinDyn(kinDyn));

        handler->setParameter("mask", std::vector<bool>{false, false, false});
        REQUIRE_FALSE(invalidTask.initialize(handler));
        handler->setParameter("mask", std::vector<bool>{true, true, true});

        handler->setParameter("lower_bound", Eigen::VectorXd(upperBound));
        handler->setParameter("upper_bound", Eigen::VectorXd(lowerBound));
        REQUIRE_FALSE(invalidTask.initialize(handler));

        handler->setParameter("upper_bound", Eigen::VectorXd::Zero(2).eval());
        REQUIRE_FALSE(invalidTask.initialize(handler));
    }
}

TEST_CASE("CoM bounding box task in QP IK")
{
    // the margin absorbs the second-order overshoot of the linearized constraint. In this test the
    // joints move up to ~10 rad/s, and without margin the CoM exits the box by up to ~2 mm
    constexpr double safetyMargin = 5e-3;
    const double dtSeconds = std::chrono::duration<double>(dt).count();

    for (int model = 0; model < 20; model++)
    {
        INFO("Model " << model);

        auto kinDyn = createKinDyn(20);
        const std::size_t dofs = kinDyn->getNrOfDegreesOfFreedom();

        Eigen::VectorXd jointPositions = Eigen::VectorXd::Zero(dofs);
        setJointPositions(kinDyn, jointPositions);
        const Eigen::Vector3d initialCoM = iDynTree::toEigen(kinDyn->getCenterOfMassPosition());

        const Eigen::Vector3d halfSize = Eigen::Vector3d::Constant(0.02);
        const Eigen::Vector3d lowerBound = initialCoM - halfSize;
        const Eigen::Vector3d upperBound = initialCoM + halfSize;

        // large joint motions that move the CoM outside the box if unconstrained
        const Eigen::VectorXd desired = Eigen::VectorXd::Random(dofs) * 2.0;
        setJointPositions(kinDyn, desired);
        const Eigen::Vector3d desiredCoM = iDynTree::toEigen(kinDyn->getCenterOfMassPosition());
        REQUIRE_FALSE(((desiredCoM.array() <= upperBound.array()).all()
                       && (desiredCoM.array() >= lowerBound.array()).all()));
        setJointPositions(kinDyn, jointPositions);

        auto handler = std::make_shared<StdImplementation>();
        handler->setParameter("robot_velocity_variable_name", robotVelocity);
        handler->setParameter("verbosity", false);

        auto boxGroup = std::make_shared<StdImplementation>();
        boxGroup->setParameter("robot_velocity_variable_name", robotVelocity);
        boxGroup->setParameter("sampling_time", dt);
        boxGroup->setParameter("klim", 0.5);
        boxGroup->setParameter("lower_bound", Eigen::VectorXd(lowerBound));
        boxGroup->setParameter("upper_bound", Eigen::VectorXd(upperBound));
        boxGroup->setParameter("safety_margin", safetyMargin);

        auto trackingGroup = std::make_shared<StdImplementation>();
        trackingGroup->setParameter("robot_velocity_variable_name", robotVelocity);
        trackingGroup->setParameter("kp", Eigen::VectorXd::Constant(dofs, 5.0).eval());

        auto ik = std::make_shared<QPFixedBaseInverseKinematics>();
        REQUIRE(ik->setKinDyn(kinDyn));
        REQUIRE(ik->initialize(handler));

        auto boxTask = std::make_shared<CoMBoundingBoxTask>();
        REQUIRE(boxTask->setKinDyn(kinDyn));
        REQUIRE(boxTask->initialize(boxGroup));
        REQUIRE(ik->addTask(boxTask, "com_bounding_box", 0));

        auto trackingTask = std::make_shared<JointTrackingTask>();
        REQUIRE(trackingTask->setKinDyn(kinDyn));
        REQUIRE(trackingTask->initialize(trackingGroup));
        REQUIRE(ik->addTask(trackingTask, "tracking", 1, Eigen::VectorXd::Ones(dofs)));

        VariablesHandler variables;
        variables.addVariable(robotVelocity, dofs + 6);
        REQUIRE(ik->finalize(variables));
        REQUIRE(trackingTask->setSetPoint(desired));

        // the CoM must never cross a face of the box, at any step
        for (int i = 0; i < 500; i++)
        {
            REQUIRE(ik->advance());
            REQUIRE(ik->isOutputValid());
            jointPositions += dtSeconds * ik->getOutput().jointVelocity;
            setJointPositions(kinDyn, jointPositions);

            const Eigen::Vector3d com = iDynTree::toEigen(kinDyn->getCenterOfMassPosition());
            REQUIRE((com.array() <= upperBound.array()).all());
            REQUIRE((com.array() >= lowerBound.array()).all());
        }

        // the robot actually moved, i.e. the constraint did not simply freeze it
        REQUIRE_FALSE(jointPositions.isZero());
    }
}
