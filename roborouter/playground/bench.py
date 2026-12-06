import os
from uuid import uuid4

from ..contracts import MODELS
from ..poke import PokeSession
from .tabletop import Tabletop


POKE_KEY_ENV = MODELS["poke-aurora"].env


class Bench:
    def __init__(self, factory=PokeSession, *, assets=None):
        self.sim = Tabletop(assets)
        self.factory = factory
        self.session = None
        self.max_turns = 12
        self.reset(0)

    def close_session(self):
        session, self.session = self.session, None
        if session:
            session.__exit__(None, None, None)

    def reset(self, seed):
        if type(seed) is not int or not 0 <= seed < 10:
            raise ValueError("Choose a layout between 1 and 10.")
        self.close_session()
        self.frame = self.sim.tick(None, [], seed)
        self.seed = seed
        self.turn = 0
        self.mode = None
        self.prompt = None
        self.version = uuid4().hex
        self.active = True

    def step(self, mode, prompt, *, api_key=None, provider_model=None):
        if not self.active or self.turn >= self.max_turns:
            raise ValueError("Reset the scene to start a new run.")
        if mode not in ("script", "poke") or not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 1024:
            raise ValueError("Choose a mode and enter a short instruction.")
        if self.mode and (mode, prompt) != (self.mode, self.prompt):
            raise ValueError("Reset before changing the task or mode.")
        key = api_key or os.getenv(POKE_KEY_ENV)
        if mode == "poke" and not self.session and not key:
            raise ValueError(f"Set {POKE_KEY_ENV} before starting the Playground.")
        self.mode, self.prompt = mode, prompt
        try:
            if mode == "script":
                # Deterministic offline motion, independent of the user's instruction.
                target = self.frame["state"].copy()
                target[0] += .04 if self.turn % 2 == 0 else -.04
                actions = [target] * 18
            else:
                if self.session is None:
                    self.session = self.factory(key, provider_model or os.getenv("PLATFORM_MODEL")).__enter__()
                actions = self.session.infer(prompt, self.frame["state"], self.frame["wrist"])
            self.frame = self.sim.tick(self.frame["checkpoint"], actions, self.seed)
            if self.session:
                self.session.acknowledge(len(actions))
            self.turn += 1
            if self.turn >= self.max_turns:
                self.stop()
        except Exception:
            self.active = False
            self.close_session()
            raise
        finally:
            self.version = uuid4().hex

    def stop(self):
        self.active = False
        self.version = uuid4().hex
        self.close_session()

    def view(self):
        return {**{k: self.frame[k] for k in ("overview", "wrist", "frames", "placements")},
                "turn": self.turn, "version": self.version, "active": self.active,
                "seed": self.seed, "mode": self.mode, "prompt": self.prompt,
                "configured": bool(os.getenv(POKE_KEY_ENV))}

    def close(self):
        try:
            self.stop()
        finally:
            self.sim.close()
