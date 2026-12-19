"""
BluePilot (full BluePilot only): Ford longitudinal mode selection, from BluePilot 7.

Every Ford gets the alpha longitudinal toggle, and the toggle decides: on = openpilot
longitudinal, off = the car's own ACC. Upstream only offers the toggle on Fords without a
radar in the DBC (CAN FD) and always runs openpilot longitudinal on the CAN Fords that have one.

Called at the end of CarInterface._get_params() in opendbc/car/ford/interface.py.
"""
from opendbc.car import structs
from opendbc.car.ford.fordcan import CanBus
from opendbc.car.ford.values import CAR, FordFlags, FordSafetyFlags
from opendbc.sunnypilot.car.ford.bluepilot.carstate_ext import (FORD_FLAG_BP_CHARGING_DATA, FORD_FLAG_BP_HEV_BATTERY_DATA,
                                                                FORD_FLAG_BP_HEV_CLUSTER_DATA, FORD_FLAG_BP_HV_CURRENT_DATA)

# BluePilot (bp-gpu): platforms whose 0x7B pack-current signal has been checked against real data (see below).
HV_CURRENT_VERIFIED_CARS = frozenset({CAR.FORD_MUSTANG_MACH_E_MK1, CAR.FORD_F_150_LIGHTNING_MK1})

# Safety param bit (ford.h): restrict a CAN Ford to the stock TX set (no ACCDATA), so the car's
# own ACC runs. Upstream's CAN Ford always gets the longitudinal set, so the bit is BluePilot's
# own and the top bit, as far as possible from where upstream adds Ford flags.
FORD_SAFETY_BP_STOCK_LONG = 0x8000


def apply_ford_ext_params(ret: structs.CarParams, alpha_long: bool, fingerprint) -> None:
  ret.alphaLongitudinalAvailable = True
  ret.openpilotLongitudinalControl = bool(alpha_long)

  safety = ret.safetyConfigs[-1]
  if ret.openpilotLongitudinalControl:
    safety.safetyParam |= FordSafetyFlags.LONG_CONTROL.value
  else:
    safety.safetyParam &= ~FordSafetyFlags.LONG_CONTROL.value
    if not ret.flags & FordFlags.CANFD:
      safety.safetyParam |= FORD_SAFETY_BP_STOCK_LONG

  # hybrid/EV data the car state reads (carstate_ext.py), from the fingerprint: the cluster's
  # hybrid display message, and all three traction battery messages
  main_bus = fingerprint[CanBus(fingerprint=fingerprint).main]
  if 0x365 in main_bus:  # Cluster_HEV_Data2
    ret.flags |= FORD_FLAG_BP_HEV_CLUSTER_DATA
  if all(addr in main_bus for addr in (0x07A, 0x24B, 0x24C)):  # Battery_Traction_1/3/4_FD1
    ret.flags |= FORD_FLAG_BP_HEV_BATTERY_DATA

  # BluePilot (bp-gpu): real HV pack current (HV_Battery_Current_BP, 0x7B, 0.05 A/bit). Reverse-engineered on a
  # Mach-E SR: it matches Ford's own BattTrac_I_EstVsc (0x185) at r=0.9997 while driving, and integrates to
  # a constant 195-198 Ah per 100% SOC over drives and DC charges (96s3p pack). On the commaCarSegments
  # fleet it gives the two pack sizes cleanly on every car -- Mach-E ~195 / ~260 Ah, F-150 Lightning ~325 /
  # ~405 Ah -- so it is the same signal on both. No ICE/hybrid Ford in the fleet sends 0x7B.
  if ret.carFingerprint in HV_CURRENT_VERIFIED_CARS and 0x7B in main_bus:
    ret.flags |= FORD_FLAG_BP_HV_CURRENT_DATA

  # BluePilot (bp-gpu): pack charge-power limit for regen sizing (Battery_Traction_5, 0x24D): a BEV that sends
  # 0x442 and either 0x24D or 0x7B above (the F-150 Lightning sends 0x442 and 0x7B but no 0x24D).
  if 0x442 in main_bus and (0x24D in main_bus or ret.flags & FORD_FLAG_BP_HV_CURRENT_DATA):
    ret.flags |= FORD_FLAG_BP_CHARGING_DATA


def apply_ford_ext_params_sp(ret: structs.CarParamsSP) -> None:
  """Called at the end of CarInterface._get_params_sp() in opendbc/car/ford/interface.py."""
  ret.intelligentCruiseButtonManagementAvailable = True  # ICBM: sunnypilot/car/ford/bluepilot/icbm.py
