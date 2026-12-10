"""Offline Ford controller tests. No vehicle, hardware interface or CAN socket is opened."""
from collections import Counter
from math import asin
import csv
from pathlib import Path
import sys
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

from opendbc.can import CANPacker
from opendbc.car.ford import carcontroller as ford
from opendbc.car.ford.values import FordSafetyFlags
from opendbc.safety.tests.libsafety.libsafety_py import libsafety, make_CANPacket

MPS_TO_MPH = 2.236936292
STOPPING = ford.LongCtrlState.stopping
PID = ford.LongCtrlState.pid


def controller(fingerprint=ford.CAR.FORD_F_150_LIGHTNING_MK1, long=True, deeper=False):
  c = ford.CarController.__new__(ford.CarController)
  safety_param = FordSafetyFlags.LIGHTNING_REGEN if deeper else 0
  c.CP = N(carFingerprint=fingerprint, openpilotLongitudinalControl=long,
           safetyConfigs=[N(safetyParam=safety_param)])
  c.CAN = N(main=0, camera=2)
  c.packer = CANPacker('ford_lincoln_base_pt')
  c.bp = N(update=lambda *_: True, step_lateral=lambda *_: ([], 0.0), step_lka=lambda *_: (0, b'', 0))
  c.bp_icbm = c.bp_hud = N(update=lambda *_: [])
  c.bp_long = ford.LongitudinalExt()
  c.frame = 0
  c.accel = c.gas = c.apply_curvature_last = 0.0
  c.brake_request = False
  return c


def inputs(request=-0.25, speed=60.0, lead=59.0, distance=40.0, state=PID,
           active=True, gas=False, brake=False, pitch=0.0, visual=None):
  cc = N(longActive=active, orientationNED=[0.0, pitch, 0.0],
         actuators=N(accel=request, longControlState=state, as_builder=N),
         cruiseControl=N(cancel=False, resume=False),
         hudControl=N(visualAlert=ford.VisualAlert.none if visual is None else visual))
  opts = N(leadOne=N(status=lead is not None, dRel=distance,
                     vRel=((lead or 0) - speed) / MPS_TO_MPH, vLead=(lead or 0) / MPS_TO_MPH), params=[])
  car = N(out=N(vEgo=speed / MPS_TO_MPH, gasPressed=gas, brakePressed=brake, cruiseState=N(available=True)),
          acc_tja_status_stock_values={'Tja_D_Stat': 0})
  return cc, opts, car


def update(c, args, stock=False):
  if stock:
    with patch.object(ford, 'lightning_lead_regen_request', return_value=None):
      _, frames = c.update(*args, 0)
  else:
    _, frames = c.update(*args, 0)
  return next((msg for msg in frames if msg[0] == 0x186), None)


def command(can):
  data = can[1]
  return (((data[6] & 3) << 8) | data[7]) * 0.01 - 5.0, bool(data[6] & 128), bool(data[6] & 64)


class TestLightningLeadRegen(unittest.TestCase):
  def test_mild_following_uses_propulsion(self):
    c = controller()
    b = controller()
    args = inputs()
    for _ in range(400):
      candidate = update(c, args)
      original = update(b, args, stock=True)
    self.assertIsNone(candidate)
    candidate = update(c, args)
    original = update(b, args, stock=True)
    self.assertEqual(command(original), (-5.0, True, True))
    self.assertEqual(command(candidate), (-0.25, False, False))

  def test_transmit_limit_and_brake_override(self):
    c = controller()
    c.accel = c.bp_long.bp_accel_last = -0.50
    candidate = update(c, inputs(request=-0.50))
    self.assertEqual(command(candidate), (-0.50, False, False))
    mode = int(ford.structs.CarParams.SafetyModel.ford)
    flags = FordSafetyFlags.LONG_CONTROL | FordSafetyFlags.CANFD
    self.assertEqual(libsafety.set_safety_hooks(mode, flags), 0)
    packet = make_CANPacket(candidate[0], candidate[2], candidate[1])
    libsafety.set_controls_allowed(True)
    self.assertTrue(libsafety.safety_tx_hook(packet))
    libsafety.set_controls_allowed(False)
    self.assertFalse(libsafety.safety_tx_hook(packet))
    addr, payload, bus = c.packer.make_can_msg('ACCDATA', 0, {'AccPrpl_A_Rq': -0.51, 'AccPrpl_A_Pred': -5.0})
    libsafety.set_controls_allowed(True)
    self.assertFalse(libsafety.safety_tx_hook(make_CANPacket(addr, bus, payload)))

  def test_existing_behavior_outside_the_mild_lead_window(self):
    for condition in (
        dict(request=-0.51), dict(request=-2.4), dict(lead=None), dict(speed=35.0, lead=31.0),
        dict(distance=18.0), dict(lead=42.0), dict(state=STOPPING), dict(active=False),
        dict(gas=True), dict(brake=True), dict(visual=ford.VisualAlert.fcw), dict(pitch=-0.10),
        dict(pitch=float("nan")), dict(lead=float("nan")),
    ):
      with self.subTest(condition=condition):
        a, b = controller(), controller()
        for c in (a, b):
          c.accel = c.bp_long.bp_accel_last = -0.25
        args = inputs(**condition)
        self.assertEqual(update(a, args), update(b, args, stock=True))

  def test_positive_pitch_keeps_mild_request_on_propulsion(self):
    for term in (0.14, 0.396, 0.401, 0.421, 0.441):
      with self.subTest(pitch_term=term):
        c = controller()
        c.accel = c.bp_long.bp_accel_last = -0.143
        args = inputs(request=-0.143, pitch=asin(term / ford.ACCELERATION_DUE_TO_GRAVITY))
        prop, brake, precharge = command(update(c, args))
        self.assertAlmostEqual(prop, -0.14)
        self.assertFalse(brake)
        self.assertFalse(precharge)

  def test_pitch_keeps_more_negative_demand_on_original_path(self):
    a, b = controller(), controller()
    args = inputs(request=-0.20, pitch=-0.05)
    for c in (a, b):
      c.accel = c.bp_long.bp_accel_last = -0.20
    self.assertEqual(update(a, args), update(b, args, stock=True))

  def test_bluepilot_longitudinal_bypass(self):
    a, b = controller(), controller()
    args = inputs()
    args[1].params = [N(key="disable_BP_long_UI", value=b"1")]
    for c in (a, b):
      c.accel = c.bp_long.bp_accel_last = -0.25
    self.assertEqual(update(a, args), update(b, args, stock=True))

  def test_stronger_request_leaves_handoff_immediately(self):
    a, b = controller(), controller()
    for _ in range(200):
      update(a, inputs())
      update(b, inputs(), stock=True)
    self.assertEqual(update(a, inputs(request=-1.20)), update(b, inputs(request=-1.20), stock=True))

  def test_deeper_regen_requires_flag_and_preserves_stronger_fallback(self):
    tests = ((False, -0.65, (-5.0, True, True)),
             (True, -0.65, (-0.65, False, False)),
             (True, -0.80, (-0.80, False, False)),
             (True, -0.81, (-5.0, True, True)))
    for enabled, demand, expected in tests:
      with self.subTest(enabled=enabled, demand=demand):
        c = controller(deeper=enabled)
        c.accel = c.bp_long.bp_accel_last = demand
        actual = command(update(c, inputs(request=demand)))
        self.assertAlmostEqual(actual[0], expected[0])
        self.assertEqual(actual[1:], expected[1:])


  def test_other_vehicle_and_ford_acc(self):
    args = inputs()
    a, b = (controller(ford.CAR.FORD_F_150_MK14) for _ in range(2))
    for c in (a, b):
      c.accel = c.bp_long.bp_accel_last = -0.25
    self.assertEqual(update(a, args), update(b, args, stock=True))
    self.assertIsNone(update(controller(long=False), args))


def number(row, key, default=None):
  return float(row[key]) if row[key] else default


def replay(file):
  windows = ((1319, 1353), (1784, 1805), (1843, 1867), (1968, 1978))
  metrics = {w: Counter() for w in windows}
  c, b = controller(), controller()
  last_sample = None
  prev = {}
  with patch.object(ford, 'lightning_lead_regen_request', wraps=ford.lightning_lead_regen_request):
    for row in csv.DictReader(file):
      t = number(row, 'elapsed_s')
      if last_sample is None or t - last_sample > 0.15:
        c, b = controller(), controller()
        prev = {}
      last_sample = t
      args = inputs(request=number(row, 'controller_accel_request_mps2', 0.0),
                    speed=number(row, 'ego_mph', 0.0), lead=number(row, 'estimated_lead_mph'),
                    distance=number(row, 'estimated_gap_m', 0.0), active=bool(number(row, 'op_long_active', 0.0)),
                    gas=bool(number(row, 'driver_gas', 0.0)), brake=bool(number(row, 'driver_brake', 0.0)))
      if not number(row, 'op_long_active', 0):
        continue
      # Hold sampled inputs for 2 or 3 native 50 Hz cycles.
      cycles = 2 + (round(t * 20) % 2)
      for _ in range(cycles):
        candidate, original = update(c, args), update(b, args, stock=True)
        update(c, args)
        update(b, args, stock=True)
        assert candidate and original
        for w in windows:
          if not (w[0] <= t <= w[1]):
            continue
          count = metrics[w]
          prop, flag, _ = command(candidate)
          assert prop >= ford.CarControllerParams.MIN_GAS - 1e-9 or prop == ford.CarControllerParams.INACTIVE_GAS
          for key, current in (('candidate_starts', flag), ('original_starts', command(original)[1])):
            if current and not prev.get((w, key), False):
              count[key] += 1
            prev[w, key] = current
          if candidate != original:
            count['changed_frames'] += 1
          if args[0].actuators.accel < ford.CarControllerParams.MIN_GAS:
            assert candidate == original
            count['strong_request_frames_preserved'] += 1
          count['frames'] += 1
  for w, count in metrics.items():
    print(w, dict(count))
    assert count['frames']
  for w in windows[:3]:
    assert metrics[w]['candidate_starts'] < metrics[w]['original_starts']
  assert metrics[windows[-1]]['strong_request_frames_preserved'] > 0


if __name__ == '__main__':
  suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestLightningLeadRegen)
  if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
    raise SystemExit(1)
  if len(sys.argv) == 2:
    with Path(sys.argv[1]).open(newline='') as f:
      replay(f)
