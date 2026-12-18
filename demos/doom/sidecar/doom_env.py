#!/usr/bin/env python3
"""ViZDoom sidecar for the Holon Doom demo.

Line-delimited JSON commands on stdin, one JSON reply per line on stdout:
  {"cmd":"reset","scenario":"basic.cfg","seed":1,"frame_skip":4,...}
  {"cmd":"step","actions":{"turn":"left","move":"forward","fire":"on"}}
  {"cmd":"async_smoke","scenario":"basic.cfg","seed":1,"steps":60,...}
  {"cmd":"close"}

Only the sidecar talks to ViZDoom; the Clojure adapter sees generic game
state (variables, labels, objects, optional downsampled gray tiles), not
Doom/Bindings APIs.

Conventions:
- Episode k of a run uses spawn seed `seed + 1000003*k`, so episode starts
  vary within a run but are paired across policies for the same seed.
- A finished episode has no fresh GameState; the last seen labels/objects/
  tiles are carried on the terminal payload so the adapter does not mistake
  episode termination for an empty room.
- With `pixels: true`, the GRAY8 screen buffer is downsampled by mean pooling
  to an 8x6 grid of tile intensities (48 ints, row-major).
"""
import json
import os
import sys
import time

import vizdoom as vd

SCENARIO_DIR = os.path.join(os.path.dirname(vd.__file__), "scenarios")

# Generic action value -> candidate ViZDoom button names (first available wins).
BUTTON_FOR = {
    ("turn", "left"): ["TURN_LEFT", "MOVE_LEFT"],
    ("turn", "right"): ["TURN_RIGHT", "MOVE_RIGHT"],
    ("turn", "still"): [],
    ("move", "forward"): ["MOVE_FORWARD"],
    ("move", "back"): ["MOVE_BACKWARD"],
    ("move", "still"): [],
    ("strafe", "left"): ["MOVE_LEFT"],
    ("strafe", "right"): ["MOVE_RIGHT"],
    ("strafe", "still"): [],
    ("fire", "on"): ["ATTACK"],
    ("fire", "off"): [],
    ("use", "on"): ["USE"],
    ("use", "off"): [],
}

TILE_ROWS = 6
TILE_COLS = 8


def cfg_path(scenario):
    if os.path.isabs(scenario) or scenario.endswith(".cfg") and os.path.exists(scenario):
        return scenario
    p = os.path.join(SCENARIO_DIR, scenario)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return p


def canon_name(button):
    s = str(button)
    return s.split(".")[-1].upper()


def make_game(scenario, frame_skip, seed, labels=True, objects=True,
              mode="sync", pixels=False):
    game = vd.DoomGame()
    game.load_config(cfg_path(scenario))
    game.set_window_visible(False)
    game.set_sound_enabled(False)
    game.set_mode(vd.Mode.ASYNC_PLAYER if mode == "async" else vd.Mode.PLAYER)
    game.set_labels_buffer_enabled(bool(labels))
    game.set_objects_info_enabled(bool(objects))
    # 160x120 GRAY8 keeps state copies small for both structured and pixel
    # modes; label coordinates scale with the screen resolution and the
    # adapter scenarios use matching screen/distance settings.
    game.set_screen_resolution(vd.ScreenResolution.RES_160X120)
    game.set_screen_format(vd.ScreenFormat.GRAY8)
    for fn in (game.set_render_hud, game.set_render_weapon,
               game.set_render_crosshair, game.set_render_decals,
               game.set_render_particles, game.set_render_effects_sprites,
               game.set_render_messages, game.set_render_screen_flashes):
        fn(False)
    # Classification/reward event channels (hit/kill/damage deltas).
    existing_vars = set(game.get_available_game_variables())
    for v in (vd.GameVariable.HITCOUNT, vd.GameVariable.KILLCOUNT,
              vd.GameVariable.DAMAGECOUNT):
        if v not in existing_vars:
            game.add_available_game_variable(v)
    if seed is not None:
        game.set_seed(int(seed))
    if frame_skip is not None:
        game.set_episode_timeout(int(game.get_episode_timeout()))
    game.init()
    # ViZDoom resets the seed during init; reseed after init so the first
    # new_episode matches later seeded resets.
    if seed is not None:
        game.set_seed(int(seed))
    return game


class Sidecar:
    def __init__(self):
        self.game = None
        self.scenario = None
        self.game_key = None
        self.frame_skip = 4
        self.mode = "sync"
        self.labels = True
        self.objects = True
        self.pixels = False
        self.pixels_grid = None
        self.tic = 0
        self.episode_index = 0
        self.last_payload = None
        self.button_names = []
        self.button_index = {}
        self.var_names = []
        self.var_objs = []

    def _refresh_meta(self):
        game = self.game
        self.button_names = [canon_name(b) for b in game.get_available_buttons()]
        self.button_index = {nm: i for i, nm in enumerate(self.button_names)}
        self.var_objs = list(game.get_available_game_variables())
        self.var_names = [canon_name(v).lower() for v in self.var_objs]

    def ensure_game(self, opts):
        scenario = opts.get("scenario", "basic.cfg")
        frame_skip = int(opts.get("frame_skip", self.frame_skip or 4))
        seed = opts.get("seed", None)
        mode = opts.get("mode", "sync")
        labels = bool(opts.get("labels", True))
        objects = bool(opts.get("objects", True))
        pixels = bool(opts.get("pixels", False))
        pg = opts.get("pixels_grid")
        if pg is not None:
            pg = (int(pg[0]), int(pg[1]))
            if pg[0] <= 0 or pg[1] <= 0:
                raise ValueError("pixels_grid rows/cols must be positive")
        key = (scenario, mode, labels, objects, pixels, pg)
        if self.game is None or self.game_key != key or opts.get("force_new", False):
            if self.game is not None:
                self.game.close()
            self.game = make_game(
                scenario, frame_skip, seed,
                labels=labels, objects=objects, mode=mode, pixels=pixels,
            )
            self.game_key = key
            self.scenario = scenario
            self.mode = mode
            self.labels = labels
            self.objects = objects
            self.pixels = pixels
            self.pixels_grid = pg
            self.episode_index = 0
            self._refresh_meta()
        self.frame_skip = frame_skip
        if opts.get("episode_timeout") is not None:
            self.game.set_episode_timeout(int(opts["episode_timeout"]))
        return self.game

    def buttons_for(self, actions):
        buttons = [False] * len(self.button_names)
        for group, value in (actions or {}).items():
            key = (str(group), str(value))
            for btn in BUTTON_FOR.get(key, []):
                idx = self.button_index.get(btn)
                if idx is not None:
                    buttons[idx] = True
                    break
        return buttons

    def payload(self, reward, done):
        game = self.game
        st = game.get_state()
        if st is None:
            vars_map = {}
            try:
                for v, nm in zip(self.var_objs, self.var_names):
                    vars_map[nm] = float(game.get_game_variable(v))
            except Exception:
                pass
            last = self.last_payload or {}
            reason = ("death" if game.is_player_dead()
                      else ("timeout" if game.is_episode_timeout_reached() else "done"))
            out = {
                "vars": vars_map,
                "labels": last.get("labels", []),
                "objects": last.get("objects", []),
                "reward": float(reward),
                "done": bool(done),
                "done_reason": reason,
                "tics": int(self.tic),
                "available_buttons": self.button_names,
            }
            if self.pixels:
                out["tiles"] = last.get("tiles", [0] * (TILE_ROWS * TILE_COLS))
            if self.pixels and self.pixels_grid:
                gr, gc = self.pixels_grid
                out["grid"] = last.get("grid", [0] * (gr * gc))
            return out
        vars_map = {}
        if st.game_variables is not None:
            for nm, val in zip(self.var_names, st.game_variables):
                vars_map[nm] = float(val)
        labels = []
        if st.labels is not None:
            for l in st.labels:
                labels.append({
                    "name": str(l.object_name),
                    "x": int(l.x), "y": int(l.y),
                    "w": int(l.width), "h": int(l.height),
                })
        objects = []
        if st.objects is not None:
            for o in st.objects:
                objects.append({
                    "name": str(o.name),
                    "x": float(o.position_x),
                    "y": float(o.position_y),
                    "angle": float(o.angle),
                })
        out = {
            "vars": vars_map,
            "labels": labels,
            "objects": objects,
            "reward": float(reward),
            "done": bool(done),
            "done_reason": ("death" if game.is_player_dead()
                            else ("timeout" if game.is_episode_timeout_reached() else "done")),
            "tics": int(self.tic),
            "available_buttons": self.button_names,
        }
        if self.pixels:
            buf = st.screen_buffer
            h, w = buf.shape[0], buf.shape[1]
            th, tw = h // TILE_ROWS, w // TILE_COLS
            cropped = buf[:th * TILE_ROWS, :tw * TILE_COLS]
            tiles = cropped.reshape(TILE_ROWS, th, TILE_COLS, tw).mean(axis=(1, 3))
            out["tiles"] = [int(round(float(v))) for v in tiles.ravel()]
            if self.pixels_grid:
                gr, gc = self.pixels_grid
                gh, gw = h // gr, w // gc
                gcropped = buf[:gh * gr, :gw * gc]
                grid = gcropped.reshape(gr, gh, gc, gw).mean(axis=(1, 3))
                out["grid"] = [int(round(float(v))) for v in grid.ravel()]
        return out

    def reset(self, opts):
        game = self.ensure_game(opts)
        seed = opts.get("seed", None)
        if seed is not None:
            # Episode k of a run starts from a deterministic, policy-independent
            # spawn (paired across policies) but varies across episodes.
            ep_seed = int(seed) + 1000003 * self.episode_index
            self.episode_index += 1
            game.set_seed(ep_seed)
        game.new_episode()
        self.tic = 0
        payload = self.payload(0.0, False)
        self.last_payload = payload
        return payload

    def step(self, opts):
        game = self.game
        if game is None:
            raise RuntimeError("reset before step")
        buttons = self.buttons_for(opts.get("actions", {}))
        fs = int(opts.get("frame_skip", self.frame_skip or 4))
        reward = game.make_action(buttons, fs)
        self.tic += fs
        done = bool(game.is_episode_finished())
        payload = self.payload(reward, done)
        if done:
            payload["total_reward"] = float(game.get_total_reward())
        else:
            self.last_payload = payload
        return payload

    def async_smoke(self, opts):
        scenario = opts.get("scenario", "basic.cfg")
        seed = opts.get("seed", 1)
        steps = int(opts.get("steps", 60))
        fs = int(opts.get("frame_skip", 4))
        game = make_game(scenario, fs, seed, labels=False, objects=False,
                         mode="async")
        try:
            game.new_episode()
            names = [canon_name(b) for b in game.get_available_buttons()]
            idx = {nm: i for i, nm in enumerate(names)}
            # One unrecorded warm-up advance absorbs async engine startup
            # drift so measured decision deltas should be exactly frame_skip.
            game.set_action([False] * len(names))
            game.advance_action(fs, True)
            init_state = game.get_state()
            init_tic = int(init_state.tic) if init_state is not None else 0
            t0 = time.perf_counter()
            actions_sent = 0
            prev_tic = init_tic
            skipped = 0
            overrun = 0
            deltas = []
            log = []
            for i in range(steps):
                if game.is_episode_finished():
                    break
                turn = "left" if (i // 4) % 2 == 0 else "right"
                actions = {"turn": turn, "fire": "off"}
                buttons = [False] * len(names)
                for group, value in actions.items():
                    for btn in BUTTON_FOR.get((group, value), []):
                        j = idx.get(btn)
                        if j is not None:
                            buttons[j] = True
                            break
                game.set_action(buttons)
                game.advance_action(fs, True)
                actions_sent += 1
                st = game.get_state()
                tic = int(st.tic) if st is not None else prev_tic
                delta = tic - prev_tic
                deltas.append(delta)
                # A delta below frame_skip would mean tics were skipped; a
                # one-tic overrun is real-time scheduler jitter (the engine
                # keeps ticking asynchronously between agent calls).
                if delta < fs:
                    skipped += fs - delta
                elif delta > fs:
                    overrun += delta - fs
                prev_tic = tic
                log.append({
                    "step": i, "tic": tic, "delta": delta,
                    "actions": actions,
                    "reward": float(game.get_last_reward()),
                })
            elapsed = time.perf_counter() - t0
            state = game.get_state()
            final_tic = int(state.tic) if state is not None else prev_tic
            tics = actions_sent * fs
            return {
                "mode": "async",
                "scenario": scenario,
                "actions_sent": actions_sent,
                "tics": tics,
                "tic_start": init_tic,
                "tic_end": final_tic,
                "tic_deltas": deltas,
                "skipped_tics": skipped,
                "overrun_tics": overrun,
                "ticrate": float(game.get_ticrate()),
                "elapsed_ms": elapsed * 1000.0,
                "tics_per_sec": tics / elapsed if elapsed > 0 else 0.0,
                "last_state": state is not None,
                "play_log": log,
            }
        finally:
            game.close()

    def close(self):
        if self.game is not None:
            self.game.close()
            self.game = None
        return {"ok": True}


def handle(sc, cmd):
    if not cmd:
        return {"ok": False, "error": "empty command"}
    c = cmd.get("cmd")
    if c == "ping":
        return {"ok": True, "pong": True}
    if c == "reset":
        return sc.reset(cmd)
    if c == "step":
        return sc.step(cmd)
    if c == "async_smoke":
        return sc.async_smoke(cmd)
    if c == "close":
        return sc.close()
    return {"ok": False, "error": "unknown command: %s" % c}


def main():
    # The sidecar allocates short-lived JSON dicts only; disabling cyclic GC
    # removes occasional multi-ms pauses from the realtime path.
    import atexit
    import gc
    import signal
    gc.disable()
    sc = Sidecar()
    closed = [False]

    def cleanup(*_args):
        if not closed[0]:
            closed[0] = True
            try:
                sc.close()
            except Exception:
                pass

    atexit.register(cleanup)
    signal.signal(signal.SIGTERM, lambda *a: (cleanup(), sys.exit(0)))
    signal.signal(signal.SIGINT, lambda *a: (cleanup(), sys.exit(0)))
    close = False
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            cmd = {}
            try:
                cmd = json.loads(line)
                reply = handle(sc, cmd)
            except Exception as e:  # report errors on the protocol, keep serving
                reply = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
            if isinstance(cmd, dict) and cmd.get("cmd") == "close":
                close = True
            if close:
                break
    finally:
        cleanup()


if __name__ == "__main__":
    main()
