// Copyright 2026 The RPent Authors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <franky/motion/cartesian_waypoint_motion.hpp>

namespace franky {

// The caller remains Franky's stock extrapolateMotion(). Only the missing-cycle
// reference changes. Pair the commanded twist with the commanded acceleration
// in the same base frame, including the wrist rotation. The normal 1 ms path,
// the Ruckig limits, the initial hold and the stop logic are unchanged.
class ContinuousCartesianWaypointMotion : public CartesianWaypointMotion {
 public:
  using CartesianWaypointMotion::CartesianWaypointMotion;

 protected:
  std::tuple<Vector7d, Vector7d, Vector7d> getDesiredState(
      const RobotState& state) const override {
    auto reference = state;
    reference.O_T_EE_d = state.O_T_EE_c;
    reference.O_dP_EE_d = state.O_dP_EE_c;
    return CartesianWaypointMotion::getDesiredState(reference);
  }
};

}  // namespace franky
