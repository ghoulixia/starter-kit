"""Temperature-band controller with one decision per air handler."""

import numpy as np

from smart_buildings.baselines.bang_bang import BangBangPolicy


class SimpleRulePolicy(BangBangPolicy):
    """Run an AHU when its mean zone temperature leaves the active band."""

    name = "simple_rule"

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.comfort_idx = self.field_names.index("comfort_mode_now")

    def _fan_pressure(self, temperature_error: float) -> float:
        return 1.0

    def _write_zone_actions(self, continuous, ahu, obs, low, high, heating):
        for zone in ahu["zone_action_indices"]:
            damper = zone.get("supply_air_damper_percentage_command")
            reheat = zone.get("reheat_valve_percentage_command")
            if damper is not None:
                continuous[damper] = 1.0
            if reheat is not None:
                continuous[reheat] = 1.0 if heating else -1.0

    def _ahu_demand(self, zone_obs, mean_temp, low, high):
        if mean_temp < low:
            return low - mean_temp
        if mean_temp > high:
            return high - mean_temp
        return 0.0

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        continuous[self.recirculation_indices] = 1.0

        low, high = (
            self.comfort_temp_window
            if obs[self.comfort_idx] > 0.5
            else self.eco_temp_window
        )
        any_heating = False

        for ahu in self.ahu_controllers:
            zone_indices = ahu["zone_obs_indices"]
            if not zone_indices:
                continue

            zone_obs = obs[zone_indices]
            mean_temp = self._denorm(float(np.mean(zone_obs)))
            demand = self._ahu_demand(zone_obs, mean_temp, low, high)
            if demand == 0.0:
                continue
            heating = demand > 0.0

            discrete[ahu["run_discrete_idx"]] = 1
            continuous[ahu["temp_idx"]] = 1.0 if heating else -1.0
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = self._fan_pressure(
                    max(0.0, low - mean_temp, mean_temp - high)
                )

            self._write_zone_actions(continuous, ahu, obs, low, high, heating)

            any_heating = any_heating or heating

        if any_heating:
            discrete[self.water_discrete_idx] = 1
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = 1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = 1.0

        return {"continuous_action": continuous, "discrete_action": discrete}


class ProportionalFanPolicy(SimpleRulePolicy):
    """Vary only the running AHU's pressure, reaching full output at 2 K."""

    name = "simple_rule_prop_fan"
    full_pressure_error_k = 2.0

    def _fan_pressure(self, temperature_error: float) -> float:
        # Ramp from 10% to 100% of the native range, then map to [-1, 1].
        return -0.8 + 1.8 * min(temperature_error / self.full_pressure_error_k, 1.0)


class FastRampFanPolicy(ProportionalFanPolicy):
    """Reach full pressure at 1 K to test a stronger comfort response."""

    name = "simple_rule_fast_fan"
    full_pressure_error_k = 1.0


class ZoneVavPolicy(ProportionalFanPolicy):
    """Keep the AHU decision, but open only VAVs that need its current mode."""

    name = "simple_rule_zone_vav"

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        obs_indices = {name: i for i, name in enumerate(self.field_names)}
        self._zone_controls = {}
        for ahu_id, rooms in self.ahu_zone_assignments.items():
            controls = []
            for room in rooms:
                vav = room.replace("room_", "VAV_")
                obs_idx = obs_indices[f"{vav}_zone_air_temperature_sensor"]
                actions = self.zone_action_indices[vav]
                controls.append((
                    obs_idx,
                    actions.get("supply_air_damper_percentage_command"),
                    actions.get("reheat_valve_percentage_command"),
                ))
            self._zone_controls[ahu_id] = controls

    def _write_zone_actions(self, continuous, ahu, obs, low, high, heating):
        for obs_idx, damper, reheat in self._zone_controls[ahu["ahu_id"]]:
            temperature = self._denorm(obs[obs_idx])
            needs_air = temperature < low if heating else temperature > high
            if needs_air:
                if damper is not None:
                    continuous[damper] = 1.0
                if heating and reheat is not None:
                    continuous[reheat] = 1.0


class ZoneDemandAhuPolicy(ZoneVavPolicy):
    """Select AHU mode by the largest zone deviation, not the mean."""

    name = "simple_rule_zone_ahu"

    def _ahu_demand(self, zone_obs, mean_temp, low, high):
        cold = low - self._denorm(float(np.min(zone_obs)))
        hot = self._denorm(float(np.max(zone_obs))) - high
        if cold <= 0.0 and hot <= 0.0:
            return 0.0
        return cold if cold > hot else -hot
