# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Articulated response to body wrenches from Newton's iterative coupling solver."""

from __future__ import annotations

import newton
import torch
import warp as wp
from newton.actuators import JointSpaceResponse
from newton.solvers.experimental.coupled import CouplingInterface, ModelView


class WrenchResponse(CouplingInterface):
    """Map a coupled solver's body wrenches to corrections of a single cached prediction.

    The view must contain one floating robot per world, with identical joint layouts.
    The Jacobian rows follow the articulation's joint order, which can differ from the
    order of the body force array. Call ``refresh`` once per frame and ``apply`` on each
    iteration with the latest forces. The prediction stays unchanged during iteration.
    """

    def __init__(self, model: ModelView, dt: float) -> None:
        self.dt = dt
        self.prediction = model.state()
        # Fold the implicit drives into the impulse response without changing the checkpoint's
        # model or the physical armature seen by the other solvers.
        self.model = ModelView(model, "wrench_response")
        armature = wp.to_torch(model.joint_armature)
        damping = wp.to_torch(model.joint_target_kd)
        stiffness = wp.to_torch(model.joint_target_ke)
        self.model.joint_armature = wp.from_torch(armature + dt * (damping + dt * stiffness))
        self.response = JointSpaceResponse(self.model)
        n = model.articulation_count
        width = model.max_dofs_per_articulation
        rows = 6 * model.max_joints_per_articulation
        self.jacobian = wp.empty((n, rows, width), dtype=float, device=model.device)
        self.subspaces = wp.empty(model.joint_dof_count, dtype=wp.spatial_vector, device=model.device)
        self.order = wp.to_torch(model.joint_child)
        self.wrenches = torch.empty((model.joint_count, 6), device=self.order.device)
        self.mobility = torch.empty((n, width, rows), device=self.order.device)
        self.acceleration = torch.empty((n, width, 1), device=self.order.device)
        self._joint_acceleration = wp.from_torch(self.acceleration.squeeze(-1))

        # Use the mean translational diagonal of J H^-1 J^T, as a light foot can have
        # much more inertia behind it than the mass of the foot alone.
        state = self.prediction
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        self.refresh(state)
        diagonal = (wp.to_torch(self.jacobian) * self.mobility.transpose(1, 2)).sum(-1).view(-1, 6)
        mass = wp.to_torch(model.body_mass)
        inverse_mass = torch.zeros_like(mass)
        inverse_mass[self.order] = diagonal[:, :3].mean(1).clamp_min(1.0e-8)
        # Let Newton's endpoint lookup handle inactive and non-body endpoints. Only this
        # private view uses effective masses, capped at the mobility of the isolated body.
        self.model.body_inv_mass = wp.from_torch(torch.minimum(inverse_mass, mass.reciprocal()))

    def refresh(self, state: newton.State) -> None:
        """Freeze the mass matrix and Jacobian at the beginning of this frame."""
        self.response.refresh(state)
        newton.eval_jacobian(self.model, state, J=self.jacobian, joint_S_s=self.subspaces)
        torch.bmm(
            wp.to_torch(self.response.inverse_blocks), wp.to_torch(self.jacobian).transpose(1, 2), out=self.mobility
        )

    def apply(self, state_in: newton.State, state_out: newton.State) -> None:
        """Apply H^-1 J^T f to the free prediction, never to the previous iterate."""
        model = self.model
        forces = wp.to_torch(state_in.body_f)
        torch.index_select(forces, 0, self.order, out=self.wrenches)
        wrench = self.wrenches.view(model.articulation_count, -1, 1)
        torch.bmm(self.mobility, wrench, out=self.acceleration)
        wp.launch(
            _correct_prediction,
            dim=model.articulation_count,
            inputs=[
                self._joint_acceleration,
                self.prediction.joint_q,
                self.prediction.joint_qd,
                model.articulation_start,
                model.joint_q_start,
                model.joint_qd_start,
                model.joint_child,
                model.joint_X_c,
                model.body_com,
                self.dt,
            ],
            outputs=[state_out.joint_q, state_out.joint_qd],
            device=model.device,
        )


@wp.kernel(enable_backward=False)
def _correct_prediction(
    acceleration: wp.array2d[float],
    q: wp.array[float],
    qd: wp.array[float],
    start: wp.array[int],
    q_start: wp.array[int],
    qd_start: wp.array[int],
    child: wp.array[int],
    child_frame: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    dt: float,
    out_q: wp.array[float],
    out_qd: wp.array[float],
):
    """Integrate the velocity correction about the root COM in its parent joint frame."""
    w = wp.tid()
    root = start[w]
    a, b = q_start[root], qd_start[root]
    # The binding validates a free root followed by scalar and fixed joints.
    for k in range(acceleration.shape[1]):
        dv = dt * acceleration[w, k]
        out_qd[b + k] = qd[b + k] + dv
        if k >= 6:
            out_q[a + k + 1] = q[a + k + 1] + dt * dv
    linear = wp.vec3(acceleration[w, 0], acceleration[w, 1], acceleration[w, 2])
    angular = wp.vec3(acceleration[w, 3], acceleration[w, 4], acceleration[w, 5])
    rotation = wp.quat(q[a + 3], q[a + 4], q[a + 5], q[a + 6])
    delta = wp.quat_from_axis_angle(wp.normalize(angular), dt * dt * wp.length(angular))
    corrected = wp.normalize(delta * rotation)
    offset = wp.transform_point(wp.transform_inverse(child_frame[root]), com[child[root]])
    shift = dt * dt * linear + (wp.quat_rotate(rotation, offset) - wp.quat_rotate(corrected, offset))
    for k in range(3):
        out_q[a + k] = q[a + k] + shift[k]
        out_q[a + 3 + k] = corrected[k]
    out_q[a + 6] = corrected[3]
