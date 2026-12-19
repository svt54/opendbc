"""BluePilot (bp-gpu): the car-state and car-init extras bp-7.1-gpu carries on top of BluePilot 7.1
(sunnypilot/car/ford/bluepilot/carstate_ext.py, interfaces_ext.py, sunnypilot/car/interfaces.py)."""
import unittest
from types import SimpleNamespace as NS

from opendbc.car import structs
from opendbc.car.ford.values import FordFlags
from opendbc.bluepilot_lateral.core.lateral_angle_ext import pscm_limit_status
from opendbc.bluepilot_lateral.core.values_ext import FORD_PINION_GEOMETRY_INDEX, FORD_PINION_GEOMETRY_SHIFT, FordSafetyFlagsSP
from opendbc.bluepilot_lateral.hosts.sunnypilot.safety_param import init_ford_safety_param_sp
from opendbc.sunnypilot.car.ford.bluepilot.carstate_ext import (CarStateExt, FORD_FLAG_BP_CHARGING_DATA, FORD_FLAG_BP_HEV_BATTERY_DATA,
                                                                FORD_FLAG_BP_HEV_CLUSTER_DATA, FORD_FLAG_BP_HV_CURRENT_DATA, can_messages)
from opendbc.sunnypilot.car.ford.bluepilot.values_bp import FordSafetyFlagsBP
from opendbc.sunnypilot.car.interfaces import _initialize_ford_bp


def _ext(flags=0, long=False):
  CP = structs.CarParams()
  CP.flags = flags
  CP.openpilotLongitudinalControl = long
  return CarStateExt(CP)


def _parsers(lim=0, pack_c=30.0, coolant_c=25.0, pack_current=0.0, charge_limit_w=80000.0):
  pt = {
    "Steering_Data_FD1": {"CcAslButtnSetDecPress": 0, "CcAslButtnSetIncPress": 0, "CcAslButtnCnclResPress": 0, "CcButtnOnOffPress": 0},
    "BCM_Lamp_Stat_FD1": {"StopLghtOn_B_Stat": 0},
    "Lane_Assist_Data3_FD1": {"LatCtlLim_D_Stat": lim},
    "Battery_Traction_1_FD1": {"BattTrac_U_LimHi": 400.0, "BattTrac_U_LimLo": 280.0, "BattTrac_U_Actl": 360.0, "BattTrac_I_Actl": 0.0},
    "Battery_Traction_3_FD1": {"BattTracSoc_Pc_MnPrtct": 2.5, "BattTracSoc_Pc_MxPrtct": 97.3, "BattTracClnt_Te_Actl": coolant_c},
    "Battery_Traction_4_FD1": {"BattTracSoc2_Pc_Actl": 55.0, "BattTrac_Te_Actl": pack_c},
    "Battery_Traction_5_FD1": {"BattTrac2_Pw_ChrgInst": charge_limit_w},
    "HV_Battery_Current_BP": {"BattTracI_Actl_BP": pack_current},
    "MtrTracData_1_FD1": {"MtrTrac2_I_Actl": 0.0},
  }
  cam = {"Traffic_RecognitnData": {"TsrVLim1MsgTxt_D_Rq": 0, "TsrVlUnitMsgTxt_D_Rq": 0}}
  return NS(vl=pt), NS(vl=cam, ts_nanos={"LaneChange_Disp": {"LaneChgStat_D_Dsply": 0}})


def _update(ext, **kw):
  cp, cp_cam = _parsers(**kw)
  ext.update(structs.CarState(), structs.CarStateSP(), cp, cp_cam)
  return ext


class TestPscmLimitFlag(unittest.TestCase):
  """LatCtlLim_D_Stat reaches the lateral library's anti-windup through CS.bp (a silent 0 would disable it)."""

  def test_canfd_reads_the_flag(self):
    ext = _update(_ext(int(FordFlags.CANFD)), lim=2)
    self.assertEqual(ext.lat_ctl_lim_stat, 2)
    self.assertEqual(pscm_limit_status(NS(bp=ext)), 2)

  def test_can_stays_zero(self):
    self.assertEqual(_update(_ext(), lim=2).lat_ctl_lim_stat, 0)

  def test_a_host_without_it_reads_zero(self):
    self.assertEqual(pscm_limit_status(NS(out=None)), 0)


class TestBatteryExtras(unittest.TestCase):
  def test_temperatures_when_the_battery_data_is_available(self):
    hb = _update(_ext(FORD_FLAG_BP_HEV_BATTERY_DATA), pack_c=31.5, coolant_c=24.0).car_state_bp["hybridBattery"]
    self.assertTrue(hb["thermalDataAvailable"])
    self.assertAlmostEqual(hb["packTempC"], 31.5)
    self.assertAlmostEqual(hb["coolantTempC"], 24.0)

  def test_the_pack_sensor_fault_and_unknown_codes_read_as_unavailable(self):
    for bad in (461.5, 461.0):  # BattTrac_Te_Actl raw 1023 "Fault" / 1022 "Unknown"
      hb = _update(_ext(FORD_FLAG_BP_HEV_BATTERY_DATA), pack_c=bad).car_state_bp["hybridBattery"]
      self.assertFalse(hb["thermalDataAvailable"], bad)

  def test_real_pack_current_where_verified(self):
    hb = _update(_ext(FORD_FLAG_BP_HEV_BATTERY_DATA | FORD_FLAG_BP_HV_CURRENT_DATA), pack_current=42.0).car_state_bp["hybridBattery"]
    self.assertAlmostEqual(hb["ampsActual"], -42.0)  # + = charging for the UI

  def test_regen_power_limit(self):
    self.assertIsNone(_update(_ext()).regen_power_limit_kw)
    self.assertAlmostEqual(_update(_ext(FORD_FLAG_BP_CHARGING_DATA), charge_limit_w=95000.0).regen_power_limit_kw, 95.0)

  def test_messages_are_optional(self):
    CP = structs.CarParams()
    CP.flags = int(FordFlags.CANFD) | FORD_FLAG_BP_CHARGING_DATA | FORD_FLAG_BP_HV_CURRENT_DATA
    pt, _ = can_messages(CP)
    names = dict(pt)
    for m in ("Battery_Traction_5_FD1", "HV_Battery_Current_BP", "Battery_Traction_1_FD1", "APIMGPS_Data_Nav_1_FD1"):
      self.assertIn(m, names)
      self.assertNotEqual(names[m], names[m], f"{m} must be optional (nan)")

  def test_bp_flag_bits_are_distinct(self):
    bits = [int(FordFlags.CANFD), int(FordFlags.HAS_BSM), int(FordFlags.ALT_STEER_ANGLE), FORD_FLAG_BP_HEV_CLUSTER_DATA,
            FORD_FLAG_BP_HEV_BATTERY_DATA, FORD_FLAG_BP_CHARGING_DATA, FORD_FLAG_BP_HV_CURRENT_DATA]
    self.assertEqual(len(set(bits)), len(bits))
    for a in bits:
      self.assertEqual(bin(a).count("1"), 1)


class TestCarInit(unittest.TestCase):
  def _init(self, params):
    CP = structs.CarParams()
    CP.brand = 'ford'
    CP.carFingerprint = 'FORD_MUSTANG_MACH_E_MK1'
    CP_SP = structs.CarParamsSP()
    init_ford_safety_param_sp(CP, CP_SP, params)
    _initialize_ford_bp(CP, CP_SP, params)
    return CP, CP_SP

  def test_regen_blend_flag_set_at_init(self):
    for on in (False, True):
      for pinion in (False, True):
        _, CP_SP = self._init({"BPLongRegenBlend": int(on), "FordPrefSteerAngleCurvature": int(pinion)})
        self.assertEqual(bool(CP_SP.safetyParam & FordSafetyFlagsBP.REGEN_BLEND), on)
        self.assertEqual(bool(CP_SP.safetyParam & FordSafetyFlagsSP.STEER_ANGLE_CURVATURE), pinion)  # untouched

  def test_vision_only_leads(self):
    self.assertTrue(self._init({"disable_ford_radar_UI": 1})[0].radarUnavailable)
    self.assertFalse(self._init({})[0].radarUnavailable)

  def test_sp_and_bp_flags_fit_the_int16_safety_param(self):
    """CP_SP.safetyParam is an Int16 in custom.capnp: bit 15 can't be used, and SP (from bit 0) and BP
    (from bit 14) bits must not overlap."""
    sp_mask = FordSafetyFlagsSP.STEER_ANGLE_CURVATURE | (0xF << FORD_PINION_GEOMETRY_SHIFT) | FordSafetyFlagsSP.BP_LATERAL
    self.assertEqual(sp_mask & FordSafetyFlagsBP.REGEN_BLEND, 0)
    top = FordSafetyFlagsSP.STEER_ANGLE_CURVATURE | (max(FORD_PINION_GEOMETRY_INDEX.values()) << FORD_PINION_GEOMETRY_SHIFT) | \
          FordSafetyFlagsSP.BP_LATERAL | FordSafetyFlagsBP.REGEN_BLEND
    self.assertLess(top, 1 << 15)


if __name__ == "__main__":
  unittest.main()
