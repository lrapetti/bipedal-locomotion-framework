/**
 * @file CoMBoundingBoxTask.h
 * @copyright 2026 Istituto Italiano di Tecnologia (IIT). This software may be modified and
 * distributed under the terms of the BSD-3-Clause license.
 */

#ifndef BIPEDAL_LOCOMOTION_IK_COM_BOUNDING_BOX_TASK_H
#define BIPEDAL_LOCOMOTION_IK_COM_BOUNDING_BOX_TASK_H

#include <array>
#include <chrono>
#include <memory>
#include <string>

#include <Eigen/Dense>

#include <iDynTree/KinDynComputations.h>

#include <BipedalLocomotion/IK/IKLinearTask.h>

namespace BipedalLocomotion
{
namespace IK
{

/**
 * CoMBoundingBoxTask is a concrete implementation of the Task. Please use this element if you
 * want to keep the position of the center of mass (CoM) inside an axis-aligned box expressed in
 * the inertial frame, i.e.
 * \f[
 * p_{-} \preceq p_{\text{CoM}} \preceq p_{+}
 * \f]
 * Following [(Kanoun, 2011)](https://ieeexplore.ieee.org/document/6301071), the constraint is
 * written at velocity level as
 * \f[
 * \begin{bmatrix} J_{\text{CoM}} \\ -J_{\text{CoM}} \end{bmatrix} \nu \preceq
 * \begin{bmatrix} k_{\text{lim}} (p_{+} - p_{\text{CoM}}) / dt \\
 *                 k_{\text{lim}} (p_{\text{CoM}} - p_{-}) / dt \end{bmatrix}
 * \f]
 * where \f$J_{\text{CoM}}\f$ is the CoM Jacobian in mixed representation, \f$\nu\f$ the
 * generalized robot velocity and \f$k_{\text{lim}} \in [0, 1]\f$ a gain limiting how fast the CoM
 * can approach the box faces. Only the rows associated to the axes enabled by the `mask` are
 * considered. If the CoM is outside the box, the task drives it back inside.
 *
 * The constraint is linear in \f$\nu\f$, while the CoM position is nonlinear in the joint
 * positions. Hence, after integrating \f$\nu\f$ over one sampling period, the CoM can overshoot
 * the constrained face by the second-order term of the CoM kinematics (plus the QP solver
 * tolerance). To strictly keep the CoM inside the box \f$[p_{-}, p_{+}]\f$, the task enforces
 * the constraint on the shrunk box \f$[p_{-} + m, p_{+} - m]\f$, where \f$m \ge 0\f$ is the
 * `safety_margin` parameter:
 * \f[
 * \begin{bmatrix} J_{\text{CoM}} \\ -J_{\text{CoM}} \end{bmatrix} \nu \preceq
 * \begin{bmatrix} k_{\text{lim}} (p_{+} - m - p_{\text{CoM}}) / dt \\
 *                 k_{\text{lim}} (p_{\text{CoM}} - p_{-} - m) / dt \end{bmatrix}
 * \f]
 * The CoM never crosses a face of \f$[p_{-}, p_{+}]\f$ as long as \f$m\f$ is larger than the
 * per-step overshoot, which scales with the square of the joint displacement in one step. For
 * revolute joints, a conservative estimate of the overshoot is
 * \f$\frac{1}{2} R \left(\sum_i |\dot{s}_i| dt\right)^2\f$, where \f$R\f$ is the largest distance
 * between the joint axes and the CoM. Hence the guarantee depends on the joint velocities: bound
 * them (e.g. with JointVelocityLimitsTask) and choose \f$m\f$ accordingly. With \f$m = 0\f$
 * (default) the box is enforced only up to the first-order approximation.
 * @note The task requires a KinDynComputations object using the mixed velocity representation.
 */
class CoMBoundingBoxTask : public IKLinearTask
{
    static constexpr std::size_t m_spaceDimension{3};

    std::array<bool, m_spaceDimension> m_mask{true, true, true}; /**< Constrained axes. */
    std::size_t m_numberOfConstrainedAxes{m_spaceDimension};

    Eigen::Vector3d m_lowerBound; /**< Lower corner of the box. */
    Eigen::Vector3d m_upperBound; /**< Upper corner of the box. */
    double m_klim{1.0}; /**< Proportional gain. */
    double m_safetyMargin{0.0}; /**< Distance from the faces kept by the linearized constraint. */

    Eigen::MatrixXd m_jacobian; /**< CoM Jacobian matrix in mixed representation. */

    std::chrono::nanoseconds m_samplingTime;

    std::string m_robotVelocityVariableName;
    System::VariablesHandler::VariableDescription m_robotVelocityVariable;

    bool m_isInitialized{false}; /**< True if the task has been initialized. */
    bool m_isValid{false}; /**< True if the task is valid. */

    std::shared_ptr<iDynTree::KinDynComputations> m_kinDyn; /**< Pointer to a KinDynComputations
                                                               object */

public:
    /**
     * Initialize the task.
     * @param paramHandler pointer to the parameters handler.
     * @note the following parameters are required by the class
     * |           Parameter Name           |      Type      |                                               Description                                                 | Mandatory |
     * |:----------------------------------:|:--------------:|:---------------------------------------------------------------------------------------------------------:|:---------:|
     * |           `sampling_time`          |    `double`    |                                        Sampling time in seconds                                           |    Yes    |
     * |    `robot_velocity_variable_name`  |    `string`    |      Name of the variable contained in `VariablesHandler` describing the robot velocity                   |    Yes    |
     * |            `lower_bound`           |    `vector`    |  Lower corner \f$p_{-}\f$ of the box expressed in the inertial frame. It must contain 3 elements          |    Yes    |
     * |            `upper_bound`           |    `vector`    |  Upper corner \f$p_{+}\f$ of the box expressed in the inertial frame. It must contain 3 elements          |    Yes    |
     * |               `klim`               |    `double`    |                     Proportional gain. It must be a number in \f$[0, 1]\f$                                |    Yes    |
     * |               `mask`               | `vector<bool>` |  Axes constrained by the task. E.g. [1,1,0] constrains only x and y. (Default value [1,1,1])              |    No     |
     * |           `safety_margin`          |    `double`    |  Non-negative margin \f$m\f$ that shrinks the box used by the linearized constraint. (Default value 0)   |    No     |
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
     * Update the bounding box. It can be called at runtime, e.g. to move the box with the
     * support polygon. The new box is used from the next call of update().
     * @note For each axis enabled by the mask, the box must satisfy
     * \f$p_{-} + m \le p_{+} - m\f$, where \f$m\f$ is the `safety_margin`.
     * @param lowerBound lower corner of the box expressed in the inertial frame.
     * @param upperBound upper corner of the box expressed in the inertial frame.
     * @return True in case of success, false otherwise.
     */
    bool setBoundingBox(Eigen::Ref<const Eigen::Vector3d> lowerBound,
                        Eigen::Ref<const Eigen::Vector3d> upperBound);

    /**
     * Update the content of the element.
     * @return True in case of success, false otherwise.
     */
    bool update() override;

    /**
     * Get the size of the task. (I.e the number of rows of the vector b). It is equal to twice
     * the number of axes enabled by the mask.
     * @return the size of the task.
     */
    std::size_t size() const override;

    /**
     * The CoMBoundingBoxTask is an inequality task.
     * @return the type of the task.
     */
    Type type() const override;

    /**
     * Determines the validity of the objects retrieved with getA() and getB()
     * @return True if the objects are valid, false otherwise.
     */
    bool isValid() const override;
};

BLF_REGISTER_IK_TASK(CoMBoundingBoxTask);

} // namespace IK
} // namespace BipedalLocomotion

#endif // BIPEDAL_LOCOMOTION_IK_COM_BOUNDING_BOX_TASK_H
