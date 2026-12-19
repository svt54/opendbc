"""
BluePilot Ford longitudinal follow control extension (full BluePilot only).

bp-7.1-gpu: bp-gpu's controller on BluePilot 7.1's interface. Called at 50 Hz from the longitudinal
block of opendbc/car/ford/carcontroller.py. The lead comes from CarControlSP.leadOne (sunnypilot copies
radarState.leadOne into it), the lane change from CarControlSP.lateralInputs, and the settings from
CarControlSP.params (BPX_LONG_PARAMS), which the host publishes.

Implements smoother highway following by classifying lead vehicle behavior
(gaining, pacing, trailing) and applying gas/accel limits per state. Also
adds split brake/precharge hysteresis for smoother deceleration.

Key features:
  - Speed deadband: BP long engages above 50 mph, disengages below 45 mph
  - Lead classification: gaining (closing in), pacing (matching), trailing (falling behind)
  - Gas limits per state: zero gas when gaining within 1.5s, capped gas when pacing
  - Rate-limited accel changes to avoid stomping the brakes
  - TTC-based emergency bypass for imminent collision scenarios
  - Mutual exclusion: brake_actuate forces gas to INACTIVE_GAS
  - Regen blend (BPLongRegenBlend): gentle decel goes through a negative
    propulsion request (regen) like stock Ford ACC, with the brake flag kept for
    real braking. On the Mach-E the brake flag alone produces ~-1 m/s^2 for any
    request, which turned every small ease-off into a brake hit (logs 4d5/50a).

The gas value is the raw planner request until encode_gas() turns it into the CAN
value (INACTIVE_GAS when propulsion is off), once, at the end of update().
"""

from collections import deque, namedtuple

import numpy as np
from numpy import clip

from opendbc.car.ford.values import CarControllerParams
from opendbc.sunnypilot.car.ford.bluepilot.lane_change_gate import close_gap_ok
from opendbc.sunnypilot.car.ford.bluepilot.published import published_bool
from opendbc.sunnypilot.car.ford.bluepilot.values_bp import (FORD_REGEN_MASS_DEFAULT_KG, FORD_REGEN_MASS_KG, REGEN_MIN_GAS,
                                                             FordSafetyFlagsBP)

# setting: default when the host doesn't publish it. The host publishes every key here (controlsd_ext.read_bpx_params).
BPX_LONG_PARAMS = {
  "disable_BP_long_UI": False,
  "disable_downhill_comp_UI": False,
  "BPLongRegenBlend": False,
  "BPLaunchBoost": True,
  "BPLaneChangeCloseGap": False,
}

# cereal's log.LaneChangeState / log.LaneChangeDirection by value (CarControlSP.lateralInputs carries the ints);
# lane_change_gate.close_gap_ok takes the names
LANE_CHANGE_STATES = ('off', 'preLaneChange', 'laneChangeStarting', 'laneChangeFinishing')
LANE_CHANGE_DIRECTIONS = ('none', 'left', 'right')

INACTIVE_GAS = CarControllerParams.INACTIVE_GAS
MIN_GAS = CarControllerParams.MIN_GAS

# Result namedtuple returned by LongitudinalExt.update()
LongitudinalResult = namedtuple('LongitudinalResult', [
  'accel',
  'gas',
  'brake_actuate',
  'precharge_actuate',
  'accel_pred_send',
  'stopping',
  'target_speed',
  'bp_long_used',
])

# Lead car as BP long sees it: distance (m), relative speed (m/s), lead speed (m/s)
Lead = namedtuple('Lead', ['d_rel', 'v_rel', 'v_lead'])

# Brake flag (AccBrkDecel_B_Rq) thresholds on pitch-compensated accel: on below `on`, off above `off`
BrakeThresholds = namedtuple('BrakeThresholds', ['on', 'off'])
BRAKE_STOCK = BrakeThresholds(on=-0.14, off=-0.06)
# Regen blend: decel down to MIN_GAS goes through regen, the brake flag only for real braking.
# Stock Ford ACC (Mach-E, routes 4e6/4f8) sends AccPrpl_A_Rq ~= AccBrkTot_A_Rq down to ~-0.9 with
# the flag off and mirrors gas into AccPrpl_A_Pred; panda (ford.h) limits gas to MIN_GAS.
BRAKE_REGEN = BrakeThresholds(on=-0.55, off=-0.40)
# Regen request calibration. In ACC mode the Mach-E delivers ~0.63-0.66x of an AccPrpl request (+ drag): measured
# delivered = 0.63 * request + 0.17 (steady state, 689 s, routes 582-58e), while a manual lift-off decelerates at
# 1.6-2.0 m/s^2. So a planned decel above REGEN_CAL_KNEE is sent as a request REGEN_CAL_SLOPE (~1/0.65) times deeper
# (planned 0.5 -> request 0.6, 1.0 -> 1.35, 1.15 -> 1.58), and everything downstream (floor, brake thresholds, the
# shortfall monitor) works in planned-decel units.
REGEN_CAL_KNEE = 0.3
REGEN_CAL_SLOPE = 1.5


def regen_request(decel):
  """AccPrpl request (m/s^2, negative) that makes the car decelerate by the planned `decel` (negative)."""
  if decel >= -REGEN_CAL_KNEE:
    return decel
  return -(REGEN_CAL_KNEE + (-decel - REGEN_CAL_KNEE) * REGEN_CAL_SLOPE)


def regen_decel(request):
  """Inverse of regen_request: the planned decel (negative) a request delivers."""
  if request >= -REGEN_CAL_KNEE:
    return request
  return -(REGEN_CAL_KNEE + (-request - REGEN_CAL_KNEE) / REGEN_CAL_SLOPE)


REGEN_PLAN_FLOOR = regen_decel(REGEN_MIN_GAS)  # deepest planned decel propulsion regen is used for (the panda's floor): -1.167
# With the panda's deeper regen floor (FordSafetyFlagsBP.REGEN_BLEND at init), regen covers planned decels down to
# REGEN_PLAN_FLOOR and the friction brakes only come in just below it.
BRAKE_REGEN_DEEP = BrakeThresholds(on=REGEN_PLAN_FLOOR - 0.05, off=REGEN_PLAN_FLOOR + 0.1)
REGEN_MIN_SPEED = 3.0  # m/s; below this (and when stopping) the stock thresholds apply
FRICTION_BACKUP_MIN_REQUEST = 0.3  # m/s^2: the failing-regen backup needs at least this much brake request to act on

# Launch from a stop (BPLaunchBoost). At a green light with no lead the e2e model pulls away with
# +0.15..+0.35 m/s^2; a held Mach-E doesn't move on that (route 537 t=373/501: +0.2..+0.34 for 1-1.5 s,
# v stayed 0), the model then decides to stop again and op holds the brake until the driver presses the
# gas. +0.4..+0.55 took ~2.3 s to roll (538 t=100). So for the first moments of a launch from a stop,
# ask for at least LAUNCH_ACCEL, until the car rolls, the planner stops again, or LAUNCH_MAX_FRAMES.
LAUNCH_ACCEL = 0.6            # m/s^2
LAUNCH_END_SPEED = 1.0        # m/s: rolling, the planner's own request takes over
LAUNCH_MAX_FRAMES = 100       # 2 s at 50 Hz
LAUNCH_MIN_REQUEST = 0.1      # only when the planner itself asks to go (the hesitant releases were +0.13..+0.34)...
LAUNCH_CONFIRM_FRAMES = 5     # ...for 0.1 s, so a one-frame blip at a stop doesn't launch
LAUNCH_HELD_SPEED = 0.1       # m/s: "stopped" for arming
LAUNCH_LEAD_MIN_GAP = 8.0     # m: no boost toward a stopped/slow car this close
LAUNCH_LEAD_SLOW = 1.0        # m/s

# How much of the pack's reported charge-power limit regen is assumed to use. Measured on manual lift-offs
# (routes 568-56e): braking power incl. drag is 93-100% of the limit at 45-78 mph, so 0.95 with the 2300 kg mass in
# values_ext.py. (It was 0.8 with 2500 kg, which put the highway regen cap at ~0.9 m/s^2 when the car delivers ~1.3.)
REGEN_LIMIT_MARGIN = 0.95


def regen_floor(panda_floor, limit_kw, v_ego, mass_kg):
  """Deepest regen (m/s^2) to ask for: the panda's floor, or shallower when the pack can't absorb it
  (full battery, cold pack). limit_kw None = not reported: the panda floor."""
  if limit_kw is None:
    return panda_floor
  max_regen_decel = REGEN_LIMIT_MARGIN * limit_kw * 1000. / (mass_kg * max(v_ego, 1.))
  return max(panda_floor, -max_regen_decel)


def regen_thresholds(floor, panda_floor):
  """Brake flag thresholds for a regen floor: the friction brakes take over just past what regen can
  do. Unlimited regen -> exactly BRAKE_REGEN(_DEEP); no regen at all -> BRAKE_STOCK."""
  base = BRAKE_REGEN_DEEP if panda_floor == REGEN_PLAN_FLOOR else BRAKE_REGEN
  if floor <= panda_floor:
    return base
  on = float(clip(floor - 0.05, base.on, BRAKE_STOCK.on))
  return BrakeThresholds(on=on, off=float(clip(on + 0.15, base.off, BRAKE_STOCK.off)))


class RegenShortfallMonitor:
  """Backup for when regen under-delivers without the limit saying so (stale or unreported limit):
  compares aEgo with how the car normally answers the regen request (0.15 s delay, 0.3 s lag, fit on
  routes 50e/50f/511) and reports a clear shortfall held for 0.8 s. Tuned on drives 50e-515 (52 min):
  0.25/0.5 s fired 7 times, mostly on slow drive-to-regen transitions that settle on their own; these
  settings fire 0 times there and still catch regen that never arrives within 0.9 s."""
  DT = 0.02  # called at 50 Hz
  DELAY_FRAMES = 8
  K = DT / (0.3 + DT)
  MIN_DECEL = 0.25       # only judge a meaningful regen request
  SHORTFALL = 0.35       # m/s^2 less decel than expected...
  HOLD_FRAMES = 40       # ...for 0.8 s when it is urgent (a collision is close)
  CALM_HOLD_FRAMES = 100  # ...but 2 s otherwise: friction brakes are for emergencies and for regen that really is failing

  def __init__(self):
    self.reset(0.0)

  def reset(self, a_ego):
    self.history = deque([a_ego] * self.DELAY_FRAMES, maxlen=self.DELAY_FRAMES)
    self.expected = a_ego
    self.count = 0

  def update(self, regen_cmd, a_ego, urgent=False):
    self.expected += self.K * (self.history[0] - self.expected)
    self.history.append(regen_cmd)
    short = self.expected < -self.MIN_DECEL and (a_ego - self.expected) > self.SHORTFALL
    self.count = self.count + 1 if short else 0
    return self.count >= (self.HOLD_FRAMES if urgent else self.CALM_HOLD_FRAMES)


class BrakeHysteresis:
  """The single brake flag decision. One state, whichever thresholds are in force."""

  def __init__(self):
    self.on = False

  def update(self, accel_pitch, thresholds, long_active):
    if not long_active or accel_pitch > thresholds.off:
      self.on = False
    elif accel_pitch < thresholds.on:
      self.on = True
    return self.on


def follow_limits(lead, lead_time_sec, op_gas, op_accel, accel_due_to_pitch):
  """(gas_lo, gas_hi, accel_lo, accel_hi) that BP long clips the planner request to.

  gaining (closing in): no gas within 1.5 s of the lead
  pacing (matching speed): gas capped at 0.2 (+ pitch), never below 0
  trailing (falling behind): planner request unchanged
  no lead: gas unchanged, accel held at 0 (coast; no friction brakes)
  """
  if lead is None:
    return op_gas, op_gas, 0.0, 0.0
  if lead.v_rel < -0.1:  # gaining
    if lead_time_sec < 1.5:
      return 0.0, 0.0, op_accel, op_accel
    return op_gas, op_gas, op_accel, op_accel
  if lead.v_rel > 0.1:  # trailing
    return op_gas, op_gas, op_accel, op_accel
  # pacing. The cap never goes below the gas floor: a steep downhill (pitch < -0.7) would
  # otherwise push it under MIN_GAS.
  return 0.0, max(0.2 + accel_due_to_pitch, MIN_GAS), op_accel, op_accel


def encode_gas(gas, long_active, brake_actuate, min_gas=MIN_GAS):
  """Planner gas request -> AccPrpl_A_Rq. Propulsion is inactive when long is off, while
  braking (never gas and brake together), or when the request is below what ford.h allows
  (min_gas: MIN_GAS, or REGEN_MIN_GAS when the panda was told about regen coasting)."""
  if not long_active or brake_actuate or gas < min_gas:
    return INACTIVE_GAS
  return float(clip(gas, min_gas, CarControllerParams.ACCEL_MAX))


class LongitudinalExt:
  """
  BluePilot longitudinal follow control extension for Ford vehicles.

  Owned by the CarController (self.bp_long). The stock carcontroller computes op_accel/op_gas
  using upstream logic, then calls LongitudinalExt.update() to apply BP follow control on top.
  """

  def __init__(self, CP=None, CP_SP=None):
    # BP longitudinal state
    self.bp_accel_last = 0.0  # last accel request actually sent (BP's or the planner's): the ramp starts here
    self.bpSpeedAllow = False
    self.bp_used_last = False
    self.handoff_ramp = False  # BP just handed back to the planner: ramp down to its request, don't step
    self.urgent = False

    # Thresholds
    self.MAX_URBAN_SPEED_MPH = 45.0
    # Max downward accel change per 50 Hz scan while BP follows a lead (and on the hand-back): 1.5 m/s^3.
    # It was 0.002 (0.1 m/s^3): a lead appearing at highway speed got ~0 decel for over a second while
    # controlsd's PID wound up, then the hand-back stepped the wound-up request onto the friction
    # brakes (-2..-3.5 m/s^2 behind a lead doing -0.3..-1, route 52d t=342/529/658).
    self.following_accel_ROC = 0.03
    self.URGENT_TTC_S = 4.0         # no ramp when a collision is this close...
    self.URGENT_LEAD_TIME_S = 1.0   # ...or the lead is this close in time

    self.brake = BrakeHysteresis()
    self.regen_blend_UI = False
    # The panda's gas floor is fixed at init (ford.h reads REGEN_BLEND once): never go deeper than it
    self.deep_regen_allowed = CP_SP is not None and bool(CP_SP.safetyParam & FordSafetyFlagsBP.REGEN_BLEND)
    self.regen_mass_kg = FORD_REGEN_MASS_KG.get(CP.carFingerprint if CP is not None else None, FORD_REGEN_MASS_DEFAULT_KG)
    self.regen_monitor = RegenShortfallMonitor()

    # Launch from a stop
    self.launch_armed = False
    self.launch_frames_left = 0
    self.launch_request_frames = 0

    # Toggles (updated from CarControlSP.params each frame)
    self.disable_BP_long_UI = BPX_LONG_PARAMS["disable_BP_long_UI"]
    self.disable_downhill_comp_UI = BPX_LONG_PARAMS["disable_downhill_comp_UI"]
    self.regen_blend_UI = BPX_LONG_PARAMS["BPLongRegenBlend"]
    self.launch_boost_UI = BPX_LONG_PARAMS["BPLaunchBoost"]
    self.lane_change_close_gap_UI = BPX_LONG_PARAMS["BPLaneChangeCloseGap"]
    self.CC_SP = None  # this frame's CarControlSP (lead, lane change)

  def update_long_params(self, CC_SP):
    """Read the longitudinal settings the host published this frame (CarControlSP.params)."""
    self.disable_BP_long_UI = published_bool(CC_SP, "disable_BP_long_UI", BPX_LONG_PARAMS)
    self.disable_downhill_comp_UI = published_bool(CC_SP, "disable_downhill_comp_UI", BPX_LONG_PARAMS)
    self.regen_blend_UI = published_bool(CC_SP, "BPLongRegenBlend", BPX_LONG_PARAMS)
    self.launch_boost_UI = published_bool(CC_SP, "BPLaunchBoost", BPX_LONG_PARAMS)
    self.lane_change_close_gap_UI = published_bool(CC_SP, "BPLaneChangeCloseGap", BPX_LONG_PARAMS)

  def _read_lead(self):
    """leadOne from CarControlSP (radarState's, copied by sunnypilot's controlsd), or None when not present."""
    lead = self.CC_SP.leadOne if self.CC_SP is not None else None
    if lead is None or not lead.status:  # status = radarState.leadOne.present
      return None
    return Lead(float(lead.dRel), float(lead.vRel), float(lead.vLead))

  def _lane_change_frees_lead(self, CS, lead, lead_time_sec, ttc_sec) -> bool:
    """True while the planner's lane-change close gap applies (the shared gate in lane_change_gate.py) and the lead
    is neither close nor closing fast: BP follow then stops capping gas against the lead being left."""
    if not self.lane_change_close_gap_UI or lead is None:
      return False
    if ttc_sec < self.URGENT_TTC_S or lead_time_sec < self.URGENT_LEAD_TIME_S:
      return False
    li, radar_lead = self.CC_SP.lateralInputs, self.CC_SP.leadOne
    if not li.valid:
      return False
    state = LANE_CHANGE_STATES[li.laneChangeState] if 0 <= li.laneChangeState < len(LANE_CHANGE_STATES) else 'off'
    direction = LANE_CHANGE_DIRECTIONS[li.laneChangeDirection] if 0 <= li.laneChangeDirection < len(LANE_CHANGE_DIRECTIONS) else 'none'
    return close_gap_ok(state, direction, bool(CS.out.leftBlindspot),
                        bool(CS.out.rightBlindspot), CS.out.vEgo, True, bool(radar_lead.radar), max(0.0, -float(radar_lead.aLeadK)),
                        bool(CS.out.standstill))

  def _bp_follow(self, CC, CS, op_accel, op_gas, accel_due_to_pitch):
    """BP long follow control. Returns (accel, gas, applied)."""
    v_ego = max(CS.out.vEgo, 0.5)
    lead = self._read_lead()

    lead_time_sec = 999.0
    ttc_sec = 120.0
    v_lead_mph = 0.0
    if lead is not None:
      v_lead_mph = lead.v_lead * 2.23694
      if lead.d_rel > 0:
        lead_time_sec = lead.d_rel / v_ego
      ttc_sec = lead.d_rel / (-lead.v_rel) if (lead.d_rel > 0 and lead.v_rel < 0) else 60.0
    lead_time_sec = float(np.clip(lead_time_sec, 0.0, 999.0))
    ttc_sec = float(np.clip(ttc_sec, 0.2, 120.0))

    if self._lane_change_frees_lead(CS, lead, lead_time_sec, ttc_sec):
      gas_lo = gas_hi = op_gas          # the planner's request already carries the shorter lane-change gap
      accel_lo = accel_hi = op_accel
    else:
      gas_lo, gas_hi, accel_lo, accel_hi = follow_limits(lead, lead_time_sec, op_gas, op_accel, accel_due_to_pitch)
    bp_gas = clip(op_gas, gas_lo, gas_hi)
    bp_accel = clip(op_accel, accel_lo, accel_hi)

    # Rate limit downward accel changes (dampen initial brake hit), from what was last sent; skip it
    # when a collision is close
    self.urgent = ttc_sec < self.URGENT_TTC_S or lead_time_sec < self.URGENT_LEAD_TIME_S
    if not self.urgent:
      bp_accel = clip(bp_accel, self.bp_accel_last - self.following_accel_ROC, 999)

    applied = (self.bpSpeedAllow and not CS.out.gasPressed and not CS.out.brakePressed and
               (lead is None or v_lead_mph > 40.0))
    return bp_accel, bp_gas, applied

  def _launch_boost(self, CC, CS, accel, gas, stopping):
    """Launch from a stop: at least LAUNCH_ACCEL until the car rolls (see LAUNCH_ACCEL). Returns (accel, gas).

    Decides on the planner's raw request (CC.actuators.accel), not `accel`: the carcontroller rate-limits
    `accel` downward from what was last sent, so after a 0.6 boost it stays positive for a while even when
    the planner already asks to stop, and the boost would keep itself going."""
    v_ego = CS.out.vEgo
    request = float(CC.actuators.accel)
    if not (CC.longActive and self.launch_boost_UI) or CS.out.gasPressed or CS.out.brakePressed:
      self.launch_armed = False
      self.launch_frames_left = 0
      self.launch_request_frames = 0
      return accel, gas
    if stopping:
      # held at a stop: arm; the planner stopping again also ends a launch in progress
      self.launch_armed = v_ego < LAUNCH_HELD_SPEED
      self.launch_frames_left = 0
      self.launch_request_frames = 0
      return accel, gas
    self.launch_request_frames = self.launch_request_frames + 1 if request > LAUNCH_MIN_REQUEST else 0
    if self.launch_armed and self.launch_request_frames >= LAUNCH_CONFIRM_FRAMES:
      self.launch_armed = False
      lead = self._read_lead()
      blocked = lead is not None and lead.d_rel < LAUNCH_LEAD_MIN_GAP and lead.v_lead < LAUNCH_LEAD_SLOW
      self.launch_frames_left = 0 if blocked else LAUNCH_MAX_FRAMES
    if self.launch_frames_left > 0:
      if v_ego >= LAUNCH_END_SPEED or request <= 0.0:
        self.launch_frames_left = 0
      else:
        self.launch_frames_left -= 1
        accel, gas = max(accel, LAUNCH_ACCEL), max(gas, LAUNCH_ACCEL)
    return accel, gas

  def update(self, CC, CC_SP, CS, op_accel, op_gas, accel_due_to_pitch, stopping, target_speed):
    """
    Apply BluePilot longitudinal follow control on top of stock op_accel/op_gas.

    Called at 50Hz from CarController.update() inside the ACC_CONTROL_STEP block,
    after stock creep compensation and rate limiting have been applied.

    Args:
      CC: CarControl with longActive
      CS: CarState with vEgo, gasPressed, brakePressed
      op_accel: Stock openpilot accel after creep comp + rate limit (m/s^2)
      op_gas: Planner gas request (m/s^2), raw: encode_gas() decides when propulsion is inactive
      CC_SP: CarControlSP (published settings, lead, lane change)
      accel_due_to_pitch: Pitch compensation value (m/s^2); clamped here by the downhill toggle
      stopping: True if in stopping state
      target_speed: Target cruise speed (km/h)

    Returns:
      LongitudinalResult namedtuple with final accel, gas, brake, precharge values.
    """
    self.CC_SP = CC_SP
    self.update_long_params(CC_SP)
    # BluePilot: downhill compensation disable
    if self.disable_downhill_comp_UI and accel_due_to_pitch < 0:
      accel_due_to_pitch = 0.
    v_ego_mph = CS.out.vEgo * 2.23694

    # Speed deadband: engage above 50 mph, disallow below 45 mph
    if v_ego_mph > self.MAX_URBAN_SPEED_MPH + 5:
      self.bpSpeedAllow = True
    if v_ego_mph < self.MAX_URBAN_SPEED_MPH:
      self.bpSpeedAllow = False

    # Which accel/gas request to send: the planner's, or BP long follow's
    accel, gas = op_accel, op_gas
    bp_long_used = False
    if not self.disable_BP_long_UI:
      bp_accel, bp_gas, bp_long_used = self._bp_follow(CC, CS, op_accel, op_gas, accel_due_to_pitch)
      if bp_long_used and CC.longActive:
        accel, gas = bp_accel, bp_gas
    # Hand-back from BP to the planner: the planner's request may have wound up while BP held it back,
    # so ramp down to it instead of stepping onto the friction brakes (unless a collision is close)
    if self.bp_used_last and not (bp_long_used and CC.longActive) and CC.longActive:
      self.handoff_ramp = True
    if self.handoff_ramp:
      if CC.longActive and not self.urgent and accel < self.bp_accel_last - self.following_accel_ROC:
        accel = self.bp_accel_last - self.following_accel_ROC
        gas = max(gas, accel)  # regen no deeper than the ramp either
      else:
        self.handoff_ramp = False
    self.bp_used_last = bp_long_used and CC.longActive
    accel, gas = self._launch_boost(CC, CS, accel, gas, stopping)
    self.bp_accel_last = accel

    # How to deliver it: one brake flag decision on the final request
    regen_active = (self.regen_blend_UI and CC.longActive and not stopping and
                    CS.out.vEgo > REGEN_MIN_SPEED)
    deep = regen_active and self.deep_regen_allowed
    gas_floor = REGEN_MIN_GAS if deep else MIN_GAS  # what the panda allows (request units)
    plan_floor = REGEN_PLAN_FLOOR if deep else MIN_GAS  # the same limit in planned-decel units
    if regen_active:
      # how much regen the pack can take right now (full battery / cold pack -> less)
      floor = regen_floor(plan_floor, getattr(getattr(CS, 'bp', None), 'regen_power_limit_kw', None), CS.out.vEgo, self.regen_mass_kg)
      thresholds = regen_thresholds(floor, plan_floor)
    else:
      thresholds = BRAKE_STOCK
    brake_actuate = self.brake.update(accel + accel_due_to_pitch, thresholds, CC.longActive)
    # Regen: any negative request is braking, so gas is never positive while decelerating
    regen_only = False
    if regen_active and not brake_actuate:
      decel_req = min(accel, gas)
      if decel_req < 0.0:
        gas = max(decel_req, floor)
        regen_only = gas < 0.0
    # Backup: regen clearly under-delivering -> friction brakes (released by the usual hysteresis). Only when there is a
    # real brake request for them to deliver: BP long holds it at 0 with no lead (decel is regen only there), and a
    # brake flag with a zero request brakes nothing while switching regen off. Quick when urgent, 2 s otherwise.
    shortfall = self.regen_monitor.update(gas, CS.out.aEgo, self.urgent) if regen_only else False
    if shortfall and accel + accel_due_to_pitch < -FRICTION_BACKUP_MIN_REQUEST:
      self.brake.on = brake_actuate = True
    if not regen_only:
      self.regen_monitor.reset(CS.out.aEgo)

    if deep and regen_only:
      gas = max(regen_request(gas), gas_floor)  # what to ask the car for to get the planned decel (rounding stays inside ford.h)
    accel = float(clip(accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))
    gas = encode_gas(gas, CC.longActive, brake_actuate, gas_floor)
    # Stock Ford mirrors the propulsion request into AccPrpl_A_Pred (op sends INACTIVE)
    accel_pred_send = gas if regen_active else INACTIVE_GAS

    return LongitudinalResult(
      accel=accel,
      gas=gas,
      brake_actuate=brake_actuate,
      precharge_actuate=brake_actuate,
      accel_pred_send=accel_pred_send,
      stopping=stopping,
      target_speed=target_speed,
      bp_long_used=bp_long_used,
    )
