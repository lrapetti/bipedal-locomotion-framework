/**
 * @file CoupledJointLimitsTask.h
 * @copyright 2026 Istituto Italiano di Tecnologia (IIT). This software may be modified and
 * distributed under the terms of the BSD-3-Clause license.
 */

#ifndef BIPEDAL_LOCOMOTION_IK_COUPLED_JOINT_LIMITS_TASK_H
#define BIPEDAL_LOCOMOTION_IK_COUPLED_JOINT_LIMITS_TASK_H

#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <iDynTree/KinDynComputations.h>

#include <BipedalLocomotion/IK/IKLinearTask.h>

namespace BipedalLocomotion
{
namespace IK
{

/**
 * CoupledJointLimitsTask is a concrete implementation of the Task. Please use this element if you
 * want to enforce position limits on linear combinations of joints, as typically happens in
 * coupled mechanisms (e.g. differential joints, parallel linkages, tendon-driven fingers).
 * Given a set of \f$m\f$ constraints, each one defined as
 * \f[
 * l_i \le c_i^\top s \le u_i
 * \f]
 * where \f$s\f$ is the vector of joint positions and \f$c_i\f$ the coupling coefficients, the
 * task represents the following inequality
 * \f[
 * \begin{bmatrix} 0 & C \\ 0 & -C \end{bmatrix} \nu \preceq
 * \begin{bmatrix} k_{\text{lim}} (u - C s) / dt \\ k_{\text{lim}} (C s - l) / dt \end{bmatrix}
 * \f]
 * where \f$C\f$ stacks the coefficients \f$c_i^\top\f$ and \f$\nu\f$ is the generalized robot
 * velocity. Following [(Kanoun, 2011)](https://ieeexplore.ieee.org/document/6301071),
 * \f$k_{\text{lim}} \in [0, 1]\f$ is a proportional gain limiting how fast the combination
 * \f$c_i^\top s\f$ can approach its bounds. Unbounded sides (missing bound) are set to infinity.
 */
class CoupledJointLimitsTask : public IKLinearTask
{
    struct Constraint
    {
        std::string name;
        Eigen::VectorXd coefficients; /**< Coefficients expressed on the full joint vector. */
        double lowerBound;
        double upperBound;
        double klim;
    };

    std::vector<Constraint> m_constraints;

    Eigen::VectorXd m_jointPosition; /**< Joints position. */

    std::chrono::nanoseconds m_samplingTime;

    std::string m_robotVelocityVariableName;

    bool m_isInitialized{false}; /**< True if the task has been initialized. */
    bool m_isValid{false}; /**< True if the task is valid. */

    std::shared_ptr<iDynTree::KinDynComputations> m_kinDyn; /**< Pointer to a KinDynComputations
                                                               object */

public:
    /**
     * Initialize the task.
     * @param paramHandler pointer to the parameters handler.
     * @note the following parameters are required by the class
     * |           Parameter Name           |        Type        |                                     Description                                         | Mandatory |
     * |:----------------------------------:|:------------------:|:---------------------------------------------------------------------------------------:|:---------:|
     * |           `sampling_time`          |      `double`      |                               Sampling time in seconds                                  |    Yes    |
     * |    `robot_velocity_variable_name`  |      `string`      |  Name of the variable contained in `VariablesHandler` describing the robot velocity     |    Yes    |
     * |           `joints_list`            | `vector<string>`   |  Names of the joints involved in the coupled constraints                                |    Yes    |
     * |         `constraints_list`         | `vector<string>`   |  Names of the groups, each one describing a coupled constraint                          |    Yes    |
     * For each element of `constraints_list` a group with the same name must contain
     * |  Group   |  Parameter Name  |   Type   |                                    Description                                                   | Mandatory |
     * |:--------:|:----------------:|:--------:|:------------------------------------------------------------------------------------------------:|:---------:|
     * | `<name>` |  `coefficients`  | `vector` | Coefficients \f$c_i\f$. Its size must be equal to the size of `joints_list`                      |    Yes    |
     * | `<name>` |  `lower_limit`   | `double` | Lower limit \f$l_i\f$. If not set the constraint is unbounded from below                          |    No     |
     * | `<name>` |  `upper_limit`   | `double` | Upper limit \f$u_i\f$. If not set the constraint is unbounded from above                          |    No     |
     * | `<name>` |      `klim`      | `double` | Proportional gain. It must be in \f$[0, 1]\f$                                                    |    Yes    |
     * At least one between `lower_limit` and `upper_limit` must be provided.
     * @return True in case of success, false otherwise.
     */
    bool initialize(std::weak_ptr<const ParametersHandler::IParametersHandler> paramHandler) override;

    /**
     * Set the kinDynComputations object.
     * @param kinDyn pointer to a kinDynComputations object.
     * @return True in case of success, false otherwise.
     */
    bool setKinDyn(std::shared_ptr<iDynTree::KinDynComputations> kinDyn) override;

    /**
     * Set the set of variables required by the task. The variables are stored in the
     * System::VariablesHandler.
     * @param variablesHandler reference to a variables handler.
     * @note The handler must contain a variable named as the parameter
     * `robot_velocity_variable_name` stored in the parameter handler. The variable represents the
     * generalized velocity of the robot, i.e. the base spatial-velocity (expressed in mixed
     * representation) and the joints velocity.
     * @return True in case of success, false otherwise.
     */
    bool setVariablesHandler(const System::VariablesHandler& variablesHandler) override;

    /**
     * Update the content of the element.
     * @return True in case of success, false otherwise.
     */
    bool update() override;

    /**
     * Get the size of the task. (I.e the number of rows of the vector b). It is equal to twice the
     * number of coupled constraints.
     * @return the size of the task.
     */
    std::size_t size() const override;

    /**
     * The CoupledJointLimitsTask is an inequality task.
     * @return the type of the task.
     */
    Type type() const override;

    /**
     * Determines the validity of the objects retrieved with getA() and getB()
     * @return True if the objects are valid, false otherwise.
     */
    bool isValid() const override;
};

BLF_REGISTER_IK_TASK(CoupledJointLimitsTask);

} // namespace IK
} // namespace BipedalLocomotion

#endif // BIPEDAL_LOCOMOTION_IK_COUPLED_JOINT_LIMITS_TASK_H
