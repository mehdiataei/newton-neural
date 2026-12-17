# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo Warp control callback that sets the robot's free acceleration (``qacc_smooth``) through applied forces.

MuJoCo Warp calls the control callback of its model once per forward pass, after it computes positions and
velocities and before it computes actuation and the free acceleration. The callback evaluates the actuator forces
of the current state and writes the generalized force that makes ``fwd_acceleration`` find the requested free
acceleration ``a`` on the robot's degrees of freedom:

.. code-block:: text

    qfrc_applied = M·a - qfrc_passive + qfrc_bias - qfrc_actuator - Jᵀ·xfrc_applied

``fwd_acceleration`` sums the smooth forces to ``qfrc_smooth = M·a`` and solves ``qacc_smooth = a``, and MuJoCo
Warp's own step then solves contacts and limits and integrates, so :class:`newton.solvers.SolverMuJoCo` steps
unchanged. Because the inertia couples every degree of freedom of a kinematic tree, the robot must own whole trees.
Isolates all use of MuJoCo Warp internals in one place.
"""

from __future__ import annotations

import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo


@wp.kernel(enable_backward=False)
def _scatter_kernel(
    free_acceleration: wp.array[wp.float32],
    world: wp.array[wp.int32],
    column: wp.array[wp.int32],
    newton_dof: wp.array[wp.int32],
    qacc: wp.array2d[wp.float32],
):
    i = wp.tid()
    qacc[world[i], column[i]] = free_acceleration[newton_dof[i]]


@wp.kernel(enable_backward=False)
def _applied_force_kernel(
    inertial_force: wp.array2d[wp.float32],
    qfrc_passive: wp.array2d[wp.float32],
    qfrc_bias: wp.array2d[wp.float32],
    qfrc_actuator: wp.array2d[wp.float32],
    qfrc_body: wp.array2d[wp.float32],
    world: wp.array[wp.int32],
    column: wp.array[wp.int32],
    qfrc_applied: wp.array2d[wp.float32],
):
    i = wp.tid()
    w, c = world[i], column[i]
    smooth = qfrc_passive[w, c] - qfrc_bias[w, c] + qfrc_actuator[w, c] + qfrc_body[w, c]
    qfrc_applied[w, c] = inertial_force[w, c] - smooth


class FreeAccelerationCallback:
    """MuJoCo Warp control callback giving the robot's degrees of freedom the free acceleration of a buffer.

    Reads ``free_acceleration`` on every call, so the caller may fill it inside a CUDA graph. Replaces the applied
    joint forces (``control.joint_f``) and body forces (``state.body_f``) of the robot, which a learned free
    acceleration already accounts for. Evaluates the actuator forces once more than the native step, so custom
    actuator callbacks of the MuJoCo Warp model must return the same forces when called twice with the same state.

    Args:
        solver: MuJoCo Warp solver instance.
        free_acceleration: Per-DOF free acceleration buffer ``[joint_dof_count]`` [rad/s^2 or m/s^2].
        dofs: Newton DOF indices of the robot, which must own whole kinematic trees of MuJoCo.
    """

    def __init__(self, solver: SolverMuJoCo, free_acceleration: wp.array[wp.float32], dofs: np.ndarray) -> None:
        import mujoco_warp

        self._mujoco_warp = mujoco_warp
        self.free_acceleration = free_acceleration
        dofs = np.asarray(dofs).reshape(-1)
        newton_dof = solver.mjc_dof_to_newton_dof.numpy()  # [world_count, mujoco_dof_count], -1 if unmapped
        robot = np.isin(newton_dof, dofs)
        worlds, columns = np.nonzero(robot)
        if len(columns) != len(dofs):
            raise ValueError("MuJoCo Warp does not simulate every joint of the robot, so it has no free acceleration")
        # The inertia couples the degrees of freedom of a tree, so a tree that holds the robot must hold nothing else:
        # in every world, each degree of freedom belongs to the robot exactly when the first of its tree does.
        _, first, inverse = np.unique(np.asarray(solver.mj_model.dof_treeid), return_index=True, return_inverse=True)
        if not np.array_equal(robot, robot[:, first[inverse]]):
            raise ValueError(
                "a kinematic tree of MuJoCo Warp holds the robot and other joints, so the free acceleration of the "
                "robot alone cannot be set"
            )
        device = solver.model.device
        self._world = wp.array(worlds, dtype=wp.int32, device=device)
        self._column = wp.array(columns, dtype=wp.int32, device=device)
        self._newton_dof = wp.array(newton_dof[worlds, columns], dtype=wp.int32, device=device)
        data = solver.mjw_data
        self._qacc = wp.zeros_like(data.qfrc_applied)  # zero but on the robot's degrees of freedom
        self._inertial_force = wp.zeros_like(data.qfrc_applied)
        self._body_force = wp.zeros_like(data.qfrc_applied)
        self._count = len(columns)

    def __call__(self, m, d) -> None:
        """Write the robot's applied forces for the current state of ``d``."""
        mjw = self._mujoco_warp
        mjw.fwd_actuation(m, d)  # the actuator forces of this state, which the step computes again unchanged
        wp.launch(
            _scatter_kernel,
            dim=self._count,
            inputs=[self.free_acceleration, self._world, self._column, self._newton_dof],
            outputs=[self._qacc],
        )
        mjw.mul_m(m, d, self._inertial_force, self._qacc)
        self._body_force.zero_()
        mjw.xfrc_accumulate(m, d, self._body_force)
        wp.launch(
            _applied_force_kernel,
            dim=self._count,
            inputs=[
                self._inertial_force,
                d.qfrc_passive,
                d.qfrc_bias,
                d.qfrc_actuator,
                self._body_force,
                self._world,
                self._column,
            ],
            outputs=[d.qfrc_applied],
        )


def set_free_acceleration(solver: SolverMuJoCo, free_acceleration: wp.array[wp.float32], dofs: np.ndarray) -> None:
    """Install a :class:`FreeAccelerationCallback` as the control callback of ``solver``'s MuJoCo Warp model.

    Leaves the state of ``solver`` as it is.

    Args:
        solver: MuJoCo Warp solver instance (no sleeping, Euler/implicit/implicitfast, actuation enabled).
        free_acceleration: Per-DOF free acceleration buffer ``[joint_dof_count]`` [rad/s^2 or m/s^2].
        dofs: Newton DOF indices of the robot.

    Raises:
        ValueError: If ``solver`` runs MuJoCo on the CPU, may sleep, integrates otherwise, disables actuation, or
            already has a control callback, or if the robot shares a kinematic tree with other joints.
    """
    import mujoco
    import mujoco_warp

    if solver.use_mujoco_cpu:
        raise ValueError("the free acceleration is set inside MuJoCo Warp. Set use_mujoco_cpu=False")
    if solver.enable_sleeping:
        # MuJoCo Warp gives a sleeping tree no free acceleration, whatever forces are applied to it.
        raise ValueError("the free acceleration cannot be set while bodies may sleep. Set enable_sleeping=False")
    if solver.mj_model.opt.integrator not in (
        mujoco.mjtIntegrator.mjINT_EULER,
        mujoco.mjtIntegrator.mjINT_IMPLICIT,
        mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    ):
        # RK4 evaluates the dynamics at four stages, and the discrete integrator solves with an effective inertia.
        raise ValueError("the free acceleration can be set under Euler, implicit or implicitfast integration only")
    model = solver.mjw_model
    if model.opt.disableflags & mujoco_warp.DisableBit.ACTUATION:
        raise ValueError("MuJoCo Warp runs no control callback with actuation disabled. Enable actuation")
    if model.callback.control is not None:
        raise ValueError("the MuJoCo Warp model already has a control callback, so the free acceleration cannot be set")
    model.callback.control = FreeAccelerationCallback(solver, free_acceleration, dofs)
