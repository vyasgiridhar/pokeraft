"""Observation bridge: PokeRaft BattleState → Metamon model input tensors.

Reads enriched state from the full Showdown engine (species, abilities, items,
status, boosts, PP, types). No local Pokedex needed — everything is in the JSON.
"""
import os

os.environ.setdefault("METAMON_ALLOW_ANY_POKE_ENV", "True")
os.environ.setdefault("METAMON_CACHE_DIR", str(os.path.join(os.path.dirname(__file__), "models")))

import numpy as np


def to_showdown_id(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


class ObservationBridge:
    def __init__(self, data_dir: str = ""):
        self.tokenizer = None
        self._try_load_tokenizer()

    def _try_load_tokenizer(self):
        try:
            from metamon.interface import DefaultObservationSpace
            self.tokenizer = DefaultObservationSpace()
            print("Loaded Metamon tokenizer")
        except Exception as e:
            print(f"Metamon tokenizer unavailable ({e}), numerical-only mode")

    def encode(self, battle_state: dict, player_id: int) -> dict:
        """Convert BattleState JSON → model input tensors.

        Returns:
          text_tokens: int32 [106]
          numbers: float32 [55]
          illegal_actions: bool [13]
        """
        p1 = battle_state.get("player1")
        p2 = battle_state.get("player2")

        if p1 and p1["id"] == player_id:
            player, opponent = p1, p2
        elif p2 and p2["id"] == player_id:
            player, opponent = p2, p1
        else:
            return self._empty_obs()

        if not opponent:
            return self._empty_obs()

        numbers = self._build_numbers(player, opponent)
        text_tokens = self._build_text_tokens(player, opponent)
        illegal = self._build_illegal_mask(player)

        return {
            "text_tokens": text_tokens,
            "numbers": numbers,
            "illegal_actions": illegal,
        }

    def _build_numbers(self, player: dict, opponent: dict) -> np.ndarray:
        """Build 55-dim numerical features from enriched Showdown state.

        Model's num_emb expects 73 = 55 (obs) + 18 (RL² extra_emb).
        """
        PAD = -2.0
        nums = np.full(55, PAD, dtype=np.float32)

        # [0] opponents remaining
        opp_alive = opponent.get("pokemon_left", 0)
        nums[0] = opp_alive / 6.0

        # [1-15] active pokemon
        active_idx = player["active"]
        active_mon = player["team"][active_idx]
        self._fill_pokemon_features(nums, 1, active_mon)

        # [16-27] 4 moves (3 features each)
        moves = active_mon.get("moves", [])
        for i in range(4):
            base = 16 + i * 3
            if i < len(moves):
                mv = moves[i]
                # Use pp ratio as a proxy for power since we don't have base power directly
                # The model mainly uses this for PP awareness
                nums[base] = 0.5  # normalized power placeholder
                nums[base + 1] = 1.0 if mv.get("pp", 0) > 0 else 0.0
                nums[base + 2] = 0.0  # priority
            else:
                nums[base:base + 3] = PAD

        # [28-32] 5 switch targets HP%
        switch_idx = 0
        for slot, mon in enumerate(player["team"]):
            if slot == active_idx:
                continue
            if switch_idx < 5:
                if not mon.get("is_fainted", True) and mon.get("max_hp", 0) > 0:
                    nums[28 + switch_idx] = mon["current_hp"] / mon["max_hp"]
                else:
                    nums[28 + switch_idx] = 0.0
                switch_idx += 1
        for i in range(switch_idx, 5):
            nums[28 + i] = PAD

        # [33-47] opponent active
        opp_active_idx = opponent["active"]
        opp_active_mon = opponent["team"][opp_active_idx]
        self._fill_pokemon_features(nums, 33, opp_active_mon)

        # [48-54] padding
        nums[48:55] = 0.0

        return nums

    def _fill_pokemon_features(self, nums: np.ndarray, offset: int, mon: dict):
        """Fill 15 features for a pokemon at offset.

        [+0] hp%, [+1] level/100, [+2-7] base stats/255, [+8-14] boosts/6
        """
        max_hp = mon.get("max_hp", 1)
        if max_hp <= 0:
            max_hp = 1
        nums[offset + 0] = mon.get("current_hp", 0) / max_hp
        nums[offset + 1] = mon.get("level", 50) / 100.0

        # Base stats from enriched state
        stats = mon.get("base_stats", {})
        nums[offset + 2] = stats.get("atk", 100) / 255.0
        nums[offset + 3] = stats.get("spa", 100) / 255.0
        nums[offset + 4] = stats.get("def", 100) / 255.0
        nums[offset + 5] = stats.get("spd", 100) / 255.0
        nums[offset + 6] = stats.get("spe", 100) / 255.0
        nums[offset + 7] = stats.get("hp", 100) / 255.0

        # Stat boosts (real values now!)
        boosts = mon.get("boosts", {})
        nums[offset + 8] = boosts.get("atk", 0) / 6.0
        nums[offset + 9] = boosts.get("spa", 0) / 6.0
        nums[offset + 10] = boosts.get("def", 0) / 6.0
        nums[offset + 11] = boosts.get("spd", 0) / 6.0
        nums[offset + 12] = boosts.get("spe", 0) / 6.0
        nums[offset + 13] = boosts.get("accuracy", 0) / 6.0
        nums[offset + 14] = boosts.get("evasion", 0) / 6.0

    def _build_text_tokens(self, player: dict, opponent: dict) -> np.ndarray:
        tokens = np.zeros(106, dtype=np.int32)
        if self.tokenizer is None:
            return tokens

        try:
            text = self._build_text_string(player, opponent)
            if hasattr(self.tokenizer, "tokenize"):
                toks = self.tokenizer.tokenize(text)
                tokens[:len(toks)] = toks[:106]
        except Exception:
            pass
        return tokens

    def _build_text_string(self, player: dict, opponent: dict) -> str:
        parts = ["<gen9randombattle> <anychoice>"]

        active = player["team"][player["active"]]
        species = to_showdown_id(active.get("species", "unknown"))
        item = to_showdown_id(active.get("item", "")) or "<no_item>"
        ability = to_showdown_id(active.get("ability", "")) or "<no_ability>"
        types = " ".join(t.lower() for t in active.get("types", []))
        status = to_showdown_id(active.get("status", "")) or "<no_status>"
        parts.append(f"<player> {species} {item} {ability} {types} <no_effect> {status}")

        # Moves
        for mv in active.get("moves", [])[:4]:
            mid = to_showdown_id(mv.get("id", mv.get("name", "")))
            parts.append(f"<move> {mid} normal")
        for _ in range(len(active.get("moves", [])), 4):
            parts.append("<move> <no_move> <no_type>")

        # Switches
        for slot, mon in enumerate(player["team"]):
            if slot == player["active"]:
                continue
            sid = to_showdown_id(mon.get("species", "unknown"))
            item_s = to_showdown_id(mon.get("item", "")) or "<no_item>"
            ability_s = to_showdown_id(mon.get("ability", "")) or "<no_ability>"
            move_names = " ".join(to_showdown_id(m.get("id", "")) for m in mon.get("moves", [])[:4])
            parts.append(f"<switch> {sid} {item_s} {ability_s} <moveset> {move_names}")
        switch_count = len(player["team"]) - 1
        for _ in range(switch_count, 5):
            parts.append("<switch> <no_pokemon> <no_item> <no_ability> <moveset>")

        # Opponent
        opp = opponent["team"][opponent["active"]]
        osid = to_showdown_id(opp.get("species", "unknown"))
        oitem = to_showdown_id(opp.get("item", "")) or "<no_item>"
        oability = to_showdown_id(opp.get("ability", "")) or "<no_ability>"
        otypes = " ".join(t.lower() for t in opp.get("types", []))
        ostatus = to_showdown_id(opp.get("status", "")) or "<no_status>"
        parts.append(f"<opponent> {osid} {oitem} {oability} {otypes} <no_effect> {ostatus}")

        weather = to_showdown_id(battle_state.get("weather", "")) if "weather" in dir() else "<no_weather>"
        parts.append(f"<conditions> <no_weather> <no_conditions> <no_conditions>")

        return " ".join(parts)

    def _build_illegal_mask(self, player: dict) -> np.ndarray:
        """13-element mask. True = illegal."""
        mask = np.ones(13, dtype=bool)

        active_idx = player["active"]
        active_mon = player["team"][active_idx]

        # Fainted → only switches legal
        if active_mon.get("is_fainted", False):
            switch_offset = 0
            for slot, mon in enumerate(player["team"]):
                if slot == active_idx:
                    continue
                if not mon.get("is_fainted", True) and mon.get("current_hp", 0) > 0:
                    if switch_offset < 5:
                        mask[4 + switch_offset] = False
                switch_offset += 1
            return mask

        # Moves: legal if PP > 0 and not disabled
        moves = active_mon.get("moves", [])
        for i in range(min(len(moves), 4)):
            mv = moves[i]
            if mv.get("pp", 0) > 0 and not mv.get("disabled", False):
                mask[i] = False

        # Switches: legal if alive and not active
        switch_offset = 0
        for slot, mon in enumerate(player["team"]):
            if slot == active_idx:
                continue
            if not mon.get("is_fainted", True) and mon.get("current_hp", 0) > 0:
                if switch_offset < 5:
                    mask[4 + switch_offset] = False
            switch_offset += 1

        # Tera (9-12): TODO — check if terastallization available
        # For now, always illegal

        return mask

    def decode_action(self, action_idx: int, player: dict) -> dict:
        """Metamon action index → our BattleAction."""
        active_idx = player["active"]

        if action_idx < 4:
            return {"type": "Attack", "move_index": action_idx}
        elif action_idx < 9:
            switch_target = action_idx - 4
            count = 0
            for slot in range(len(player["team"])):
                if slot == active_idx:
                    continue
                if count == switch_target:
                    return {"type": "Switch", "slot": slot}
                count += 1
            return {"type": "Default"}
        elif action_idx < 13:
            move_idx = action_idx - 9
            return {"type": "Tera", "move_index": move_idx}
        else:
            return {"type": "Default"}

    def _empty_obs(self) -> dict:
        return {
            "text_tokens": np.zeros(106, dtype=np.int32),
            "numbers": np.full(55, -2.0, dtype=np.float32),
            "illegal_actions": np.ones(13, dtype=bool),
        }
