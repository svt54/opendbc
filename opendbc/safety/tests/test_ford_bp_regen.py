#!/usr/bin/env python3
# BluePilot (bp-gpu): regen coasting (FordSafetyFlagsBP.REGEN_BLEND, bit 14 of the SP safety param). With the flag the
# propulsion request may go down to REGEN_MIN_GAS (-1.6); without it the stock -0.5 floor holds (test_ford.py
# re-checks that). The inherited test_gas_safety_check sweeps both signals.
import unittest

import opendbc.safety.tests.test_ford as ford
from opendbc.sunnypilot.car.ford.bluepilot.values_bp import FordSafetyFlagsBP, REGEN_MIN_GAS


class TestFordRegenCANFDLongitudinalSafety(ford.TestFordCANFDLongitudinalSafety):
  _safety_param_sp = FordSafetyFlagsBP.REGEN_BLEND
  MIN_GAS = REGEN_MIN_GAS

  def test_deep_regen_needs_the_flag(self):
    """The deeper floor is the flag's doing: same message, flag cleared at init -> rejected."""
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._tx(self._acc_command_msg(-0.9, self.INACTIVE_ACCEL, False)))
    self._safety_param_sp = 0  # re-run init without the flag
    self.setUp()
    self.safety.set_controls_allowed(True)
    self.assertFalse(self._tx(self._acc_command_msg(-0.9, self.INACTIVE_ACCEL, False)))
    self.assertTrue(self._tx(self._acc_command_msg(-0.5, self.INACTIVE_ACCEL, False)))

  def test_the_regen_floor_is_exactly_minus_1_6(self):
    """-1.6 is accepted, anything deeper is not; without the init flag the deep floor must not exist."""
    self.safety.set_controls_allowed(True)
    self.assertEqual(REGEN_MIN_GAS, -1.6)
    for gas in (-0.9, -1.2, -1.5, -1.6):
      self.assertTrue(self._tx(self._acc_command_msg(gas, self.INACTIVE_ACCEL, False)), gas)
    for gas in (-1.61, -2.0, -3.0):
      self.assertFalse(self._tx(self._acc_command_msg(gas, self.INACTIVE_ACCEL, False)), gas)
    self._safety_param_sp = 0
    self.setUp()
    self.safety.set_controls_allowed(True)
    for gas in (-1.2, -1.6):
      self.assertFalse(self._tx(self._acc_command_msg(gas, self.INACTIVE_ACCEL, False)), gas)


if __name__ == "__main__":
  unittest.main()
