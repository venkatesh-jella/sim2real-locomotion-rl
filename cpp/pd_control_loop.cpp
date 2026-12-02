// Fixed-rate joint PD control loop, the layer that sits under an RL policy on a robot.
//
// The policy runs at a low rate (here 50 Hz) and outputs target joint positions.
// A PD controller runs at a high rate (here 1 kHz) and turns those targets into
// torques: tau = Kp * (q_target - q) - Kd * qdot, clamped to the motor limit.
//
// Real-time rules followed here:
//   * no heap allocation inside the loop (fixed-size std::array only)
//   * absolute-time scheduling with sleep_until, so timing error does not accumulate
//   * deadline misses are counted, not ignored
//
// The "robot" is a simulated single joint (inertia + viscous friction) so the file
// builds and runs anywhere:  g++ -O2 -std=c++17 pd_control_loop.cpp -o pd && ./pd

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>

namespace {

constexpr int kJoints = 3;
constexpr double kControlHz = 1000.0;
constexpr double kPolicyHz = 50.0;
constexpr double kDt = 1.0 / kControlHz;
constexpr int kPolicyEvery = static_cast<int>(kControlHz / kPolicyHz);

struct JointState {
  std::array<double, kJoints> q{};
  std::array<double, kJoints> qd{};
};

struct PDGains {
  std::array<double, kJoints> kp{60.0, 60.0, 30.0};
  std::array<double, kJoints> kd{2.0, 2.0, 1.0};
  std::array<double, kJoints> torque_limit{40.0, 40.0, 20.0};
};

// Stand-in for the learned policy: a periodic gait target (hip, knee, ankle).
std::array<double, kJoints> PolicyTarget(double t) {
  const double w = 2.0 * M_PI * 1.0;  // 1 Hz stride
  return {0.45 * std::sin(w * t), -0.6 * std::max(0.0, std::sin(w * t + M_PI / 3)) - 0.05,
          0.2 * std::sin(w * t - M_PI / 4)};
}

std::array<double, kJoints> PDTorque(const JointState& s, const std::array<double, kJoints>& target,
                                     const PDGains& g) {
  std::array<double, kJoints> tau{};
  for (int i = 0; i < kJoints; ++i) {
    double u = g.kp[i] * (target[i] - s.q[i]) - g.kd[i] * s.qd[i];
    tau[i] = std::clamp(u, -g.torque_limit[i], g.torque_limit[i]);
  }
  return tau;
}

// Simulated plant: I * qdd = tau - b * qd   (semi-implicit Euler).
void SimulateStep(JointState& s, const std::array<double, kJoints>& tau) {
  constexpr std::array<double, kJoints> inertia{0.05, 0.04, 0.01};
  constexpr std::array<double, kJoints> damping{0.1, 0.1, 0.05};
  for (int i = 0; i < kJoints; ++i) {
    double qdd = (tau[i] - damping[i] * s.qd[i]) / inertia[i];
    s.qd[i] += qdd * kDt;
    s.q[i] += s.qd[i] * kDt;
  }
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;
  const auto period = std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(kDt));
  const int total_ticks = static_cast<int>(2.0 * kControlHz);  // run 2 seconds

  JointState state;
  PDGains gains;
  std::array<double, kJoints> target{};
  int deadline_misses = 0;
  double worst_late_us = 0.0, sq_err = 0.0;

  auto next = clock::now();
  for (int tick = 0; tick < total_ticks; ++tick) {
    const double t = tick * kDt;
    if (tick % kPolicyEvery == 0) target = PolicyTarget(t);  // 50 Hz policy update

    const auto tau = PDTorque(state, target, gains);           // 1 kHz PD
    SimulateStep(state, tau);
    for (int i = 0; i < kJoints; ++i) sq_err += std::pow(target[i] - state.q[i], 2);

    next += period;
    const auto now = clock::now();
    if (now > next) {
      ++deadline_misses;
      worst_late_us = std::max(worst_late_us, std::chrono::duration<double, std::micro>(now - next).count());
      next = now;  // resynchronize instead of bursting to catch up
    } else {
      std::this_thread::sleep_until(next);
    }
  }

  std::printf("ticks: %d at %.0f Hz (policy %.0f Hz)\n", total_ticks, kControlHz, kPolicyHz);
  std::printf("tracking RMS error: %.4f rad\n", std::sqrt(sq_err / (total_ticks * kJoints)));
  std::printf("deadline misses: %d (worst %.1f us late)\n", deadline_misses, worst_late_us);
  return 0;
}
