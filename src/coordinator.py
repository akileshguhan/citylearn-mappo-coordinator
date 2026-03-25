import numpy as np
import json
import os
import requests

class Coordinator:
    """
    Hierarchical Coordinator for 5-building MAPPO.

    Every timestep:
      - Rule-based layer runs (zero latency, always)
      - LLM layer triggers only on anomalies (if use_llm=True)

    Output per timestep: coordination_signal of shape (n_agents, 2)
      signal[i] = [slot_i, norm_aggregate_demand]
        slot_i               : -1=discharge, 0=hold, 1=charge
        norm_aggregate_demand: [0,1] grid stress signal
    """

    MAX_SIMULTANEOUS_CHARGERS = 2
    SOC_ANOMALY_THRESHOLD     = 0.70   # 3+ buildings above this → anomaly
    SOC_CHARGE_CUTOFF         = 0.85   # don't charge above this
    SOC_DISCHARGE_CUTOFF      = 0.30   # don't discharge below this
    PEAK_PRICE_PERCENTILE     = 75     # top 25% prices = peak

    def __init__(self, n_agents=5, use_llm=False):
        self.n_agents       = n_agents
        self.use_llm        = use_llm

        # Running max for demand normalization (updated each step)
        self.max_demand_seen = 1.0

        # Price history for dynamic peak threshold
        self.price_history   = []

        # LLM call counter for logging
        self.llm_calls       = 0

    # ------------------------------------------------------------------
    # Main Entry Point
    # ------------------------------------------------------------------

    def get_coordination_signal(self, env, obs_list):
        """
        Called every timestep BEFORE agents act.

        Returns
        -------
        coord_signal : np.ndarray, shape (n_agents, 2)
            coord_signal[i] = [slot_i, norm_aggregate_demand]
        """
        soc_values       = self._extract_soc(env)
        prices           = self._extract_prices(obs_list)
        agg_demand       = self._compute_aggregate_demand(env)
        norm_demand      = self._normalize_demand(agg_demand)

        # Update price history for dynamic threshold
        self.price_history.append(float(np.mean(prices)))

        # --- Rule-based layer (always runs) ---
        slots = self._rule_based_assign(soc_values, prices)

        # --- LLM layer (only on anomaly, only if enabled) ---
        if self.use_llm and self._is_anomaly(soc_values, norm_demand):
            slots = self._llm_assign(soc_values, prices, agg_demand,
                                     norm_demand, slots)

        # Build output signal
        coord_signal = np.zeros((self.n_agents, 2), dtype=np.float32)
        for i in range(self.n_agents):
            coord_signal[i, 0] = float(slots[i])   # slot: -1, 0, or 1
            coord_signal[i, 1] = norm_demand        # same for all agents
        return coord_signal

    def reset(self):
        """Call at the start of each episode."""
        self.max_demand_seen = 1.0
        self.price_history   = []

    # ------------------------------------------------------------------
    # Rule-Based Layer
    # ------------------------------------------------------------------

    def _rule_based_assign(self, soc_values, prices):
        """
        Assigns charge/hold/discharge slots to each building.

        Rules (in priority order):
          1. Never charge above SOC_CHARGE_CUTOFF
          2. Never discharge below SOC_DISCHARGE_CUTOFF
          3. During peak price: discharge buildings with high SoC
          4. During low price : allow up to MAX_SIMULTANEOUS_CHARGERS,
             prioritizing buildings with lowest SoC
          5. Otherwise        : hold
        """
        slots      = [0] * self.n_agents
        peak_price = self._get_peak_threshold()
        avg_price  = float(np.mean(prices))
        is_peak    = avg_price >= peak_price

        if is_peak:
            # Peak: discharge where possible, hold otherwise
            for i in range(self.n_agents):
                if soc_values[i] > self.SOC_DISCHARGE_CUTOFF:
                    slots[i] = -1
                else:
                    slots[i] = 0
        else:
            # Off-peak: let up to MAX_SIMULTANEOUS_CHARGERS buildings charge
            # Sort by SoC ascending → lowest SoC gets charging priority
            priority_order = np.argsort(soc_values)
            chargers_assigned = 0
            for idx in priority_order:
                if (chargers_assigned < self.MAX_SIMULTANEOUS_CHARGERS
                        and soc_values[idx] < self.SOC_CHARGE_CUTOFF):
                    slots[idx] = 1
                    chargers_assigned += 1
                else:
                    slots[idx] = 0

        return slots

    def _is_anomaly(self, soc_values, norm_demand):
        """
        Triggers LLM escalation when:
          - 3 or more buildings are simultaneously above SOC_ANOMALY_THRESHOLD
          - OR normalized aggregate demand exceeds 0.85
        """
        high_soc_count = sum(1 for s in soc_values
                             if s > self.SOC_ANOMALY_THRESHOLD)
        return high_soc_count >= 3 or norm_demand > 0.85

    # ------------------------------------------------------------------
    # LLM Layer
    # ------------------------------------------------------------------

    def _llm_assign(self, soc_values, prices, agg_demand,
                    norm_demand, fallback_slots):
        """
        Calls Anthropic API for nuanced slot assignment on anomaly timesteps.
        Falls back to rule-based result on any failure.
        """
        prompt = self._build_prompt(soc_values, prices, agg_demand, norm_demand)

        try:
            response = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key"        : os.environ["ANTHROPIC_API_KEY"],
                    "anthropic-version": "2023-06-01",
                    "content-type"     : "application/json",
                },
                json={
                    "model"     : "claude-sonnet-4-6",
                    "max_tokens": 256,
                    "messages"  : [{"role": "user", "content": prompt}],
                },
                timeout=10,
            )
            response.raise_for_status()
            content = response.json()["content"][0]["text"].strip()

            # Strip markdown fences if present
            content = content.replace("```json", "").replace("```", "").strip()
            parsed  = json.loads(content)
            raw     = parsed["slots"]   # list of 5 values: -1, 0, or 1

            # Validate: enforce MAX_SIMULTANEOUS_CHARGERS hard cap
            slots  = [int(np.clip(v, -1, 1)) for v in raw]
            slots  = self._enforce_charger_cap(slots, soc_values)

            self.llm_calls += 1
            return slots

        except Exception as e:
            # Any failure → fall back to rule-based silently
            print(f"[Coordinator] LLM fallback (rule-based used): {e}")
            return fallback_slots

    def _build_prompt(self, soc_values, prices, agg_demand, norm_demand):
        building_lines = "\n".join(
            f"  Building {i+1}: SoC={soc_values[i]:.2f}, "
            f"price={prices[i]:.4f}"
            for i in range(self.n_agents)
        )
        return f"""You are coordinating 5 building battery storage agents.
An anomaly has been detected (high simultaneous SoC or grid stress).

Building states:
{building_lines}

Aggregate grid demand (normalized): {norm_demand:.3f}  (1.0 = maximum seen)
Raw aggregate demand: {agg_demand:.2f} kWh

Hard constraint: at most {self.MAX_SIMULTANEOUS_CHARGERS} buildings may charge simultaneously.

Assign each building a slot:
 1 = charge  (only if SoC < 0.85)
 0 = hold
-1 = discharge  (only if SoC > 0.30)

Goal: flatten aggregate demand, avoid simultaneous charging spikes,
prefer discharging during high grid stress.

Respond ONLY with valid JSON, no explanation, no markdown:
{{"slots": [slot_1, slot_2, slot_3, slot_4, slot_5]}}"""

    def _enforce_charger_cap(self, slots, soc_values):
        """
        Post-process LLM slots to guarantee MAX_SIMULTANEOUS_CHARGERS.
        If LLM assigned too many chargers, demote lowest-priority ones to hold.
        Priority = lowest SoC charges first.
        """
        charger_indices = [i for i, s in enumerate(slots) if s == 1]
        if len(charger_indices) <= self.MAX_SIMULTANEOUS_CHARGERS:
            return slots

        # Sort chargers by SoC descending → highest SoC loses charging slot
        charger_indices.sort(key=lambda i: soc_values[i], reverse=True)
        excess = charger_indices[:len(charger_indices) - self.MAX_SIMULTANEOUS_CHARGERS]
        for i in excess:
            slots[i] = 0
        return slots

    # ------------------------------------------------------------------
    # Helper Extractors
    # ------------------------------------------------------------------

    def _extract_soc(self, env):
        """
        Extract current SoC for each building.
        Uses non-zero history pattern (same as mappo_evaluate.py).
        """
        soc_values = []
        for building in env.buildings:
            try:
                soc_arr = building.electrical_storage.soc
                nonzero = soc_arr[soc_arr > 0]
                soc_val = float(nonzero[-1]) if len(nonzero) > 0 else 0.5
            except Exception:
                soc_val = 0.5
            soc_values.append(soc_val)
        return soc_values

    def _extract_prices(self, obs_list):
        """
        Extract electricity price from each building's observation.
        In citylearn_challenge_2022_phase_1, pricing is at index 24.
        Falls back to uniform [0.1] if index is out of range.
        """
        prices = []
        PRICE_IDX = 24
        for obs in obs_list:
            try:
                prices.append(float(obs[PRICE_IDX]))
            except (IndexError, TypeError):
                prices.append(0.1)
        return prices

    def _compute_aggregate_demand(self, env):
        """
        Sum of net electricity consumption across all buildings.
        net_electricity_consumption is the building's total load minus
        local generation — positive means drawing from grid.
        """
        total = 0.0
        for building in env.buildings:
            try:
                hist = np.array(building.net_electricity_consumption)
                if len(hist) > 0:
                    total += float(hist[-1])
            except Exception:
                pass
        return max(total, 0.0)

    def _normalize_demand(self, agg_demand):
        """Normalize using running max — updates each timestep."""
        if agg_demand > self.max_demand_seen:
            self.max_demand_seen = agg_demand
        return float(agg_demand / self.max_demand_seen) if self.max_demand_seen > 0 else 0.0

    def _get_peak_threshold(self):
        """
        Dynamic peak price threshold.
        Uses 75th percentile of observed prices so far.
        Falls back to 0.1 if not enough history.
        """
        if len(self.price_history) < 10:
            return 0.1
        return float(np.percentile(self.price_history,
                                   self.PEAK_PRICE_PERCENTILE))
