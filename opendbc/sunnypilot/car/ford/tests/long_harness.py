"""Golden-output harness for Ford longitudinal control (BluePilot).

Drives the full Mach-E CarController (carcontroller.py + LongitudinalExt + fordcan packing)
through deterministic scenarios and records every ACCDATA (0x186) frame it sends. The golden
file pins today's CAN output byte for byte, so refactors of the longitudinal path can prove
they don't change what reaches the car.

The scenario inputs are generated from fixed seeds (nothing but the outputs is stored), so the
fixture stays small and readable as code.

Regenerate the fixture only for an intentional behavior change, and say why in the commit:
  python -m opendbc.sunnypilot.car.ford.tests.long_harness --regen
"""
import argparse
import os
from dataclasses import dataclass, field

import numpy as np

from openpilot.cereal import messaging
from opendbc.can.dbc import DBC
from opendbc.car import structs
from opendbc.car.ford.interface import CarInterface
from opendbc.car.ford.values import CAR
from opendbc.sunnypilot.car.ford.bluepilot.longitudinal_ext import LongitudinalExt
from opendbc.sunnypilot.car.ford.bluepilot.values_bp import FordSafetyFlagsBP

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), 'long_golden.npz')
DEEP_REGEN = '_deep_regen_flag'  # scenario key (not a Param): set FordSafetyFlagsBP.REGEN_BLEND at init
REGEN_LIMIT_KW = '_regen_limit_kw'  # scenario key: frame -> pack charge-power limit (kW), or None
CAR_NO_REGEN = '_car_no_regen'      # scenario key: the car silently delivers no regen (coasts instead)
LIMIT_SHAPES = [('city', 'mixed'), ('highway_cross', 'gaining'), ('stop', 'gaining')]


def _limit_ramp(i, n=2000):
  """Pack charge-power limit falling from 120 kW to 0 over the scenario (full battery / cold pack)."""
  return max(0.0, 120.0 * (1.0 - i / (0.8 * n)))
ACCDATA = 0x186
DT = 0.01  # CarController runs at 100 Hz
LongCtrlState = structs.CarControl.Actuators.LongControlState


def _make_cc_sp(params: dict, lead):
  """CarControlSP as the host publishes it (bp-7.1): the scenario's settings in .params (the others keep
  BPX_LONG_PARAMS's defaults, which are params_keys.h's) and radarState.leadOne copied into .leadOne."""
  m = messaging.new_message('carControlSP')
  c = m.carControlSP
  settings = [(k, v) for k, v in params.items() if not k.startswith('_')]
  c.init('params', len(settings))
  for i, (k, v) in enumerate(settings):
    c.params[i].key = k
    c.params[i].value = b"1" if v else b"0"
  if lead is not None:
    present, d_rel, v_rel, v_lead = lead
    c.leadOne.status = bool(present)
    c.leadOne.dRel, c.leadOne.vRel, c.leadOne.vLead = float(d_rel), float(v_rel), float(v_lead)
  return m.as_reader().carControlSP


@dataclass
class Frame:
  accel: float
  v_ego: float
  pitch: float = 0.0
  long_active: bool = True
  gas_pressed: bool = False
  brake_pressed: bool = False
  stopping: bool = False
  lead: tuple | None = None  # (present, dRel, vRel, vLead), None = radarState invalid


@dataclass
class Scenario:
  name: str
  params: dict
  frames: list = field(default_factory=list)


# ---------------------------------------------------------------- scenario generation

def _ou(rng, n, mean, sigma, theta, x0):
  """Ornstein-Uhlenbeck random walk: a plausible planner accel request."""
  x = np.empty(n)
  x[0] = x0
  for i in range(1, n):
    x[i] = x[i - 1] + theta * (mean - x[i - 1]) * DT + sigma * np.sqrt(DT) * rng.standard_normal()
  return x


def _lead_track(rng, n, v_ego, kind):
  """Lead car around ego. kind: gaining / pacing / trailing / mixed / none / invalid / close."""
  if kind == 'invalid':
    return [None] * n
  if kind == 'none':
    return [(False, 0.0, 0.0, 0.0)] * n
  out = []
  d = rng.uniform(20, 60)
  for i in range(n):
    if kind == 'mixed':
      phase = (i // 300) % 3
      v_rel = (-1.5, 0.0, 1.5)[phase] + 0.05 * rng.standard_normal()
    elif kind == 'close':  # low TTC: fast closing at short range
      v_rel = -6.0
    else:
      v_rel = {'gaining': -1.0, 'pacing': 0.03, 'trailing': 1.0}[kind] + 0.02 * rng.standard_normal()
    d = max(2.0, d + v_rel * DT)
    if kind == 'close' and d < 6.0:
      d = 40.0
    out.append((True, d, v_rel, max(0.0, v_ego[i] + v_rel)))
  return out


def _speed_profile(kind, n):
  t = np.arange(n) * DT
  if kind == 'city':
    return 9.0 + 4.0 * np.sin(2 * np.pi * t / 25.0)
  if kind == 'highway_cross':  # 40 -> 56 -> 40 mph, crossing the 45/50 mph BP deadband both ways
    return (40.0 + 16.0 * np.sin(np.pi * t / t[-1])) / 2.23694
  if kind == 'highway':
    return 28.0 + 1.5 * np.sin(2 * np.pi * t / 30.0)
  if kind == 'stop':  # decel to standstill, hold, pull away
    return np.interp(t, [0, 8, 10, 14, 20], [12.0, 0.0, 0.0, 0.0, 6.0])
  raise ValueError(kind)


def build_scenarios():
  scenarios = []
  param_sets = []
  for regen in (False, True):
    for bp_long_off in (False, True):
      for downhill_off in (False, True):
        param_sets.append({'BPLongRegenBlend': regen, 'disable_BP_long_UI': bp_long_off,
                           'disable_downhill_comp_UI': downhill_off})
  # regen coasting with the panda's deeper floor (FordSafetyFlagsBP.REGEN_BLEND set at init)
  for bp_long_off in (False, True):
    for downhill_off in (False, True):
      param_sets.append({'BPLongRegenBlend': True, 'disable_BP_long_UI': bp_long_off,
                         'disable_downhill_comp_UI': downhill_off, DEEP_REGEN: True})
  for deep in (False, True):
    param_sets.append({'BPLongRegenBlend': True, 'disable_BP_long_UI': False, 'disable_downhill_comp_UI': True,
                       DEEP_REGEN: deep, REGEN_LIMIT_KW: _limit_ramp})
  param_sets.append({'BPLongRegenBlend': True, 'disable_BP_long_UI': False, 'disable_downhill_comp_UI': True,
                     DEEP_REGEN: True, CAR_NO_REGEN: True})
  shapes = [('city', 'mixed'), ('city', 'invalid'), ('highway_cross', 'pacing'), ('highway_cross', 'none'),
            ('highway', 'gaining'), ('highway', 'trailing'), ('highway', 'close'), ('stop', 'gaining')]
  seed = 0
  for p in param_sets:
    for speed_kind, lead_kind in (LIMIT_SHAPES if (REGEN_LIMIT_KW in p or CAR_NO_REGEN in p) else shapes):
      seed += 1
      rng = np.random.default_rng(seed)
      n = 2000 if speed_kind != 'stop' else 2000
      v = _speed_profile(speed_kind, n)
      accel = _ou(rng, n, mean=-0.1, sigma=1.2, theta=1.5, x0=0.0)
      accel = np.clip(accel, -3.0, 1.8)
      pitch = _ou(rng, n, mean=-0.01, sigma=0.02, theta=0.5, x0=0.0)  # +/- ~3% grade
      lead = _lead_track(rng, n, v, lead_kind)
      frames = []
      for i in range(n):
        # overrides and engagement toggles at fixed points in every scenario
        long_active = not (700 <= i < 760)
        gas = 1200 <= i < 1260
        brake = 1500 <= i < 1530
        stopping = speed_kind == 'stop' and 760 <= i < 1400
        frames.append(Frame(accel=float(accel[i]), v_ego=float(v[i]), pitch=float(pitch[i]),
                            long_active=long_active, gas_pressed=gas, brake_pressed=brake,
                            stopping=stopping, lead=lead[i]))
      flags = f"regen{int(p['BPLongRegenBlend'])}-bpoff{int(p['disable_BP_long_UI'])}-dh{int(p['disable_downhill_comp_UI'])}"
      flags += '-deep' if p.get(DEEP_REGEN) else ''
      flags += '-lim' if REGEN_LIMIT_KW in p else ''
      flags += '-noregen' if p.get(CAR_NO_REGEN) else ''
      name = f"{speed_kind}-{lead_kind}-{flags}"
      scenarios.append(Scenario(name, p, frames))
  return scenarios


# ---------------------------------------------------------------- running the real CarController

_dbc = DBC('ford_lincoln_base_pt')


def _zeros(msg_name):
  m = next(x for x in _dbc.addr_to_msg.values() if x.name == msg_name)
  return {sig: 0.0 for sig in m.sigs}


def _make_cc(fr: Frame):
  m = messaging.new_message('carControl')
  c = m.carControl
  c.enabled = c.longActive = fr.long_active
  c.actuators.accel = fr.accel
  c.actuators.longControlState = LongCtrlState.stopping if fr.stopping else LongCtrlState.pid
  c.orientationNED = [0.0, fr.pitch, 0.0]
  return m.as_reader().carControl


def run_scenario(sc: Scenario):
  """Returns (acc_bytes uint8[N,8], bp_long_used bool[N]) for every ACCDATA frame sent."""
  orig_update = LongitudinalExt.update
  bp_used = []

  def recording_update(self, *args, **kwargs):
    res = orig_update(self, *args, **kwargs)
    bp_used.append(bool(getattr(res, 'bp_long_used', False)))
    return res

  LongitudinalExt.update = recording_update
  try:
    CP = CarInterface.get_non_essential_params(CAR.FORD_MUSTANG_MACH_E_MK1)
    CP.openpilotLongitudinalControl = True
    CP_SP = CarInterface.get_non_essential_params_sp(CP, CAR.FORD_MUSTANG_MACH_E_MK1)
    if sc.params.get(DEEP_REGEN):
      CP_SP.safetyParam |= FordSafetyFlagsBP.REGEN_BLEND
    CI = CarInterface(CP, CP_SP)
    CS = CI.CS
    CS.buttons_stock_values = _zeros('Steering_Data_FD1')
    CS.acc_tja_status_stock_values = _zeros('ACCDATA_3')
    CS.lkas_status_stock_values = _zeros('IPMA_Data')
    acc = []
    # the car answers the last ACCDATA it got: 0.15 s delay + 0.3 s first-order lag (fit on 50e/50f/511)
    a_car, target, pending = 0.0, 0.0, [0.0] * 15
    for i, fr in enumerate(sc.frames):
      pending.append(target)
      a_car += DT / (0.3 + DT) * (pending.pop(0) - a_car)
      CS.out.aEgo = a_car
      CS.bp.regen_power_limit_kw = sc.params.get(REGEN_LIMIT_KW, lambda _i: None)(i)
      CS.out.vEgo = CS.out.vEgoRaw = fr.v_ego
      CS.out.gasPressed, CS.out.brakePressed = fr.gas_pressed, fr.brake_pressed
      CS.out.standstill = fr.v_ego < 0.01
      _, sends = CI.CC.update(_make_cc(fr), _make_cc_sp(sc.params, fr.lead), CS, int(i * DT * 1e9))
      for addr, dat, _bus in sends:
        if addr == ACCDATA:
          acc.append(np.frombuffer(dat, dtype=np.uint8))
          target = _car_target(dat, regen_works=not sc.params.get(CAR_NO_REGEN))
    return np.array(acc, dtype=np.uint8), np.array(bp_used, dtype=bool)
  finally:
    LongitudinalExt.update = orig_update


def _car_target(dat, regen_works=True):
  """What the car does with an ACCDATA frame: brake request when the brake flag is on, else the
  propulsion request when active, else coast. (Bit layout as in safety/modes/ford.h.)"""
  if dat[6] & 0xC0:
    return (((dat[0] & 0x1F) << 8) | dat[1]) * 0.0039 - 20.0
  gas = (((dat[6] & 0x3) << 8) | dat[7]) * 0.01 - 5.0
  if gas <= -4.9 or (gas < 0.0 and not regen_works):
    return 0.0
  return gas


def run_all():
  return {sc.name: run_scenario(sc) for sc in build_scenarios()}


def decode(acc_bytes):
  """ACCDATA bytes -> dict of signal arrays (for readable failure messages)."""
  from opendbc.can.parser import CANParser
  p = CANParser('ford_lincoln_base_pt', [('ACCDATA', 50)], 0)
  out = {k: [] for k in ('AccBrkTot_A_Rq', 'AccPrpl_A_Rq', 'AccPrpl_A_Pred', 'AccBrkDecel_B_Rq', 'AccBrkPrchg_B_Rq')}
  for i, row in enumerate(acc_bytes):
    p.update([(int(i * 2e7), [(ACCDATA, bytes(row), 0)])])
    for k in out:
      out[k].append(p.vl['ACCDATA'][k])
  return {k: np.array(v) for k, v in out.items()}


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  ap.add_argument('--regen', action='store_true', help='rewrite the golden fixture from the current code')
  args = ap.parse_args()
  results = run_all()
  if args.regen:
    np.savez_compressed(GOLDEN_PATH, **{f'{k}__acc': v[0] for k, v in results.items()},
                        **{f'{k}__bp': v[1] for k, v in results.items()})
    print(f'wrote {GOLDEN_PATH}: {len(results)} scenarios, {sum(len(v[0]) for v in results.values())} ACCDATA frames')
  else:
    for k, (acc, bp) in results.items():
      print(k, len(acc), int(bp.sum()))
