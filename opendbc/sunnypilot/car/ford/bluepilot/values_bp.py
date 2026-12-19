"""BluePilot (bp-gpu): Ford longitudinal constants that are not part of the lateral library."""


class FordSafetyFlagsBP:
  """BluePilot-only Ford safety flags, in the same SP safety param (current_safety_param_sp,
  a uint16) as the lateral library's FordSafetyFlagsSP (bit 0: pinion source, bits 1-4: pinion
  geometry index, bit 5: BP lateral).

  sunnypilot allocates brand SP flags from bit 0 upward; BluePilot allocates from bit 14
  downward so an upstream Ford SP flag can't land on a BP bit. Bit 15 is unusable: CP_SP
  .safetyParam is an Int16 in custom.capnp, and 1 << 15 doesn't fit (card would fail to
  serialize CarParamsSP). Next free BP bit: 13.
  """
  # Regen coasting (BPLongRegenBlend) set at car init: the panda then accepts propulsion
  # (AccPrpl_A_Rq/AccPrpl_A_Pred) requests down to REGEN_MIN_GAS instead of MIN_GAS.
  REGEN_BLEND = 1 << 14


# Deepest propulsion (regen) request with FordSafetyFlagsBP.REGEN_BLEND set, m/s^2 (AccPrpl_A_Rq / AccPrpl_A_Pred). Must
# match ford.h (raw 340). Stock Ford ACC (Mach-E, routes 4e6/4f8) only sends down to ~-0.88. In ACC mode the car delivers
# only ~0.63-0.66x of a propulsion request (+ drag) and it saturates around 1.0-1.4 m/s^2 whatever is asked (routes
# 59e/5a0/5ab: requests 1.8-3.0 delivered a mean of 1.1-1.4, p90 1.6-1.9; 5ab t=478 got 0.9-1.0 for a plan of 1.1-1.5 and
# the friction flag flickered), while a request through the brake path (AccBrkTot, flag on) is blended regen-first
# (decel 2.0-2.1 with 80-90% of the braking power landing in the pack, like a lift-off). So propulsion regen is used only
# up to a planned decel of ~1.15 (request -1.6, calibrated in longitudinal_ext.py) and everything harder goes through the
# brake path. The live pack limit (regen_floor in longitudinal_ext.py) still cuts it when the pack can't absorb that.
REGEN_MIN_GAS = -1.6


# Loaded mass (kg) for estimating how much regen the pack can absorb: max regen decel ~= charge
# power limit / (mass x speed). Fit on manual lift-offs (routes 568-56e): at 45-78 mph the braking power
# (2300 kg x decel x speed, which includes drag) equals 93-100% of the charge limit, so 2300 kg with
# REGEN_LIMIT_MARGIN 0.95 reproduces the delivered regen; the old 2500 kg with 0.8 undershot it by ~35%.
FORD_REGEN_MASS_KG = {
  'FORD_MUSTANG_MACH_E_MK1': 2300.,
  'FORD_F_150_LIGHTNING_MK1': 3500.,
}
FORD_REGEN_MASS_DEFAULT_KG = 3000.
