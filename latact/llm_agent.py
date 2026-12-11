"""LLM agent (Claude or Codex) that controls the Adroit hand by emitting latent actions for a frozen action decoder.

Every `latents_per_call * hold_steps` env steps the agent gets
  - the current camera image and proprioceptive state,
  - sparsely sampled past camera images,
  - a subsampled history of the latents it executed and the proprioceptive states it saw,
  - its own notes from the previous call,
  - optionally (in-context learning) a human demo encoded into the same latent space with the decoder's encoder,
and answers with `latents_per_call` latent vectors z. Each z is held for `hold_steps` env steps; the decoder is
re-evaluated at every step with the current conditioning state, a = decode(z, cond_t) (chunked decoders: one z -> H
actions). Backends:
  claude : Anthropic Messages API (needs ANTHROPIC_API_KEY or an `ant auth login` profile; `pip install anthropic`)
  claude_code : Claude Code CLI in headless mode (`claude -p`): runs on a Claude subscription (claude.ai login)
  codex  : `codex exec` CLI (uses your Codex login), images attached with -i
  file   : writes each prompt (text + PNGs) to <out>/pending/ and waits for call_XXX.answer.json (human or any
           external agent in the loop)
  zero / random : no LLM (z = 0 = decoder prior mean, or z ~ N(0, sigma^2)); for testing the pipeline and as baselines
Every backend answers in the same structured output (pydantic model `action_model`: observation, plan,
latents.step_k.z_i with the exact shape spelled out), enforced by the API (claude: messages.parse) or --output-schema (codex).

  python -m latact.llm_agent --config latact/configs/llm_agent.yaml
  python -m latact.llm_agent --config latact/configs/llm_agent.yaml --set agent.backend=codex env.episodes=1
Writes <out>/{config.yaml, summary.json}, <out>/demo/ (the in-context demo: prompt.txt + images, encoded latents .npz,
replay video) and per episode ep_XXX/{trace.md (reasoning + plan + latents per call), calls.jsonl, rollout.npz
(per-step state / z / action / reward), video.mp4, prompts/}.
"""
import argparse
import base64
import contextlib
import io
import json
import os
import subprocess
import tempfile
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import yaml
from PIL import Image
from pydantic import ConfigDict, Field, ValidationError, create_model

from latact.action_reps import IdentityRep, LinearRep, RepeatRep, load_rep
from latact.envs import DT, SUCCESS_STEPS, make_env

# ----------------------------------------------------------------------------------------------- task descriptions
TASK_TEXT = {
    "relocate": (
        "A simulated Adroit robot hand (24-DoF five-fingered hand on a 6-DoF arm: 3 translation + 3 rotation, 30 actuators "
        "in total) is above a table. A ball lies on the table and a translucent green sphere marks the target. Grasp the "
        "ball, lift it and carry it into the green target, then hold it there. Success = the ball stays within the target "
        f"for more than {SUCCESS_STEPS['relocate']} control steps of the episode."
    ),
    "pen": (
        "A simulated Adroit robot hand (24 actuators: 2 wrist + 22 finger joints; the arm is fixed) holds a blue pen. "
        "Rotate the pen in hand until its orientation matches the goal pen floating beside the hand (the goal direction "
        "is also part of the state). Do not drop the pen. Success = orientation matched for more than "
        f"{SUCCESS_STEPS['pen']} control steps of the episode."
    ),
}
TASK_TEXT["door"] = (
    "A simulated Adroit robot hand (28 actuators: arm slide/rotation, wrist and fingers) is in front of a door with a "
    "latch handle. Grasp the handle, press it down to release the latch and pull the door open (hinge angle above "
    f"1.35 rad). Success = the door is open for more than {25} control steps of the episode.")
TASK_TEXT["hammer"] = (
    "A simulated Adroit robot hand (26 actuators: wrist and fingers on a fixed arm) is next to a hammer and a board with "
    "a nail. Pick up the hammer and strike the nail until it is driven into the board. Success = the nail is driven in "
    f"(within 1 cm of its goal depth) for more than {25} control steps of the episode.")
JOINT_GROUPS = {  # actuator / hand-qpos layout (same order for actions and hand joint angles)
    "relocate": [("arm_xyz", 0, 3), ("arm_rot", 3, 6), ("wrist", 6, 8), ("index", 8, 12), ("middle", 12, 16),
                 ("ring", 16, 20), ("little", 20, 25), ("thumb", 25, 30)],
    "pen": [("wrist", 0, 2), ("index", 2, 6), ("middle", 6, 10), ("ring", 10, 14), ("little", 14, 19), ("thumb", 19, 24)],
}
JOINT_GROUPS["door"] = [("hand", 0, 28)]  # actuator layout not broken down further
JOINT_GROUPS["hammer"] = [("hand", 0, 26)]
STD_GROUPS = {  # full standard-observation layout where it does not start with the actuated hand joints
    "door": [("hand_joints", 0, 27), ("latch", 27, 28), ("door_hinge", 28, 29), ("palm_pos", 29, 32),
             ("handle_pos", 32, 35), ("palm_minus_handle", 35, 38), ("door_open", 38, 39)],
    "hammer": [("joints", 0, 27), ("hammer_vel", 27, 33), ("palm_pos", 33, 36), ("hammer_pos", 36, 39),
               ("hammer_rot", 39, 42), ("nail_pos", 42, 45), ("nail_impact", 45, 46)],
}
STD_EXTRA = {  # standard-observation entries after the hand joints
    "relocate": [("palm_minus_ball", 30, 33), ("palm_minus_target", 33, 36), ("ball_minus_target", 36, 39)],
    "pen": [("pen_pos", 24, 27), ("pen_vel", 27, 33), ("pen_dir", 33, 36), ("goal_dir", 36, 39),
            ("pen_pos_err", 39, 42), ("pen_dir_err", 42, 45)],
}
PROPRIO_EXTRA = {"relocate": [("palm_minus_target", 30, 33)], "pen": [("goal_dir", 24, 27)]}


def state_groups(task, mode, dim):
    if task in STD_GROUPS:
        return STD_GROUPS[task] if mode == "std" else [(mode, 0, dim)]
    hand = JOINT_GROUPS[task]
    if mode == "hand":
        return hand
    if mode == "proprio":
        return hand + PROPRIO_EXTRA[task]
    if mode == "std":
        return hand + STD_EXTRA[task]
    return [(mode, 0, dim)]


def fmt_vec(x, nd=2):
    return "[" + ", ".join(f"{v:.{nd}f}" for v in np.asarray(x).ravel()) + "]"


def fmt_state(x, groups, nd=2):
    return " ".join(f"{name}={fmt_vec(x[a:b], nd)}" for name, a, b in groups)


def world_positions(task, u):
    """World-frame xyz (m) of the hand (palm grasp point), the object and, for relocate, the target."""
    if task == "door":
        return {k: np.array(v, np.float32) for k, v in
                {"palm": u.data.site_xpos[u.grasp_site_id], "handle": u.data.site_xpos[u.handle_site_id]}.items()}
    w = {"palm": u.data.site_xpos[u.S_grasp_site_id],
         {"relocate": "ball", "pen": "pen", "hammer": "hammer"}[task]: u.data.xpos[u.obj_body_id]}
    if task == "relocate":
        w["target"] = u.data.site_xpos[u.target_obj_site_id]
    if task == "hammer":
        w["nail"] = u.data.site_xpos[u.target_obj_site_id]
    return {k: np.array(v, np.float32) for k, v in w.items()}


def fmt_world(w, nd=2):
    return "world: " + " ".join(f"{k}={fmt_vec(v, nd)}" for k, v in w.items())


# ------------------------------------------------------------------------------------------------------ utilities
def resolve(path, cache_dir=None):
    """Local path, or hf://<user>/<repo>/<file in repo> (downloaded and cached via huggingface_hub)."""
    if not path or path == "full" or not str(path).startswith("hf://"):
        return path
    parts = path[len("hf://"):].split("/")
    from huggingface_hub import hf_hub_download

    return hf_hub_download("/".join(parts[:2]), "/".join(parts[2:]), cache_dir=cache_dir)


def png_bytes(frame):
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    return buf.getvalue()


def set_dotted(cfg, key, value):
    d = cfg
    *head, last = key.split(".")
    for k in head:
        d = d.setdefault(k, {})
    d[last] = yaml.safe_load(value)


class Camera:
    """env.render() (default free camera) or a named MuJoCo camera of the model."""

    def __init__(self, env, size, camera=None):
        self.env, self.camera = env, camera
        if camera is not None:
            import mujoco

            self.renderer = mujoco.Renderer(env.unwrapped.model, size, size)

    def __call__(self):
        if self.camera is None:
            return self.env.render().copy()
        self.renderer.update_scene(self.env.unwrapped.data, camera=self.camera)
        return self.renderer.render().copy()


# ----------------------------------------------------------------------------------------------------- decoder
class Decoder:
    def __init__(self, path, act_dim, repeat=1):
        rep = load_rep(path, act_dim)
        self.rep = RepeatRep(rep, repeat) if repeat > 1 else rep
        self.dim, self.cond_mode, self.chunk = self.rep.dim, self.rep.cond_mode, getattr(self.rep, "chunk", 1)
        self.act_dim = act_dim
        self.path = path

    @torch.no_grad()
    def decode(self, z, cond):
        """z (dim,), cond (cond_dim,) -> list of `chunk` actions (act_dim,) in [-1, 1]."""
        a = self.rep.decode(torch.as_tensor(z, dtype=torch.float32)[None], torch.as_tensor(cond, dtype=torch.float32)[None])
        return list(a.clamp(-1, 1)[0].numpy().reshape(self.chunk, -1))

    @torch.no_grad()
    def encode(self, A, C):
        """A (N, chunk * act_dim), C (N, cond_dim) -> Z (N, dim)."""
        rep = self.rep.base if isinstance(self.rep, RepeatRep) else self.rep
        return rep.encode(torch.as_tensor(A, dtype=torch.float32), torch.as_tensor(C, dtype=torch.float32)).numpy()

    def describe(self, task):
        r = self.rep.base if isinstance(self.rep, RepeatRep) else self.rep
        kind = getattr(r, "kind", "?")
        if isinstance(r, IdentityRep):
            return ("There is no latent space: z IS the action, i.e. the normalized joint position targets of all "
                    f"{self.dim} actuators in [-1, 1] (actuator layout: {', '.join(f'{n}={a}:{b}' for n, a, b in JOINT_GROUPS[task])}).")
        if isinstance(r, LinearRep):
            s = (f"The decoder is linear ({kind.upper()}, state-independent): a = mean_demo_action + W (scale * z). "
                 "z = 0 gives the average human-demo hand pose.")
        else:
            name = {"vae": "conditional VAE", "sae": "sparse autoencoder", "vq": "VQ-VAE"}.get(kind, kind)
            cond = {"none": "nothing (state-independent)", "hand": "the hand joint angles", "proprio": "hand joint angles + goal",
                    "std": "the full standard observation (hand, object and goal)", "priv_approx": "standard observation + velocities",
                    "priv": "the full simulator state"}.get(self.cond_mode, self.cond_mode)
            if self.cond_mode == "none":
                s = (f"The decoder is UNCONDITIONAL: a frozen {name.replace('conditional ', '')} decoder trained on human "
                     "demonstrations, a = tanh(f(z)). "
                     "It does not see the state, so a given z always decodes to the same joint targets (an absolute "
                     "arm/hand pose command); z = 0 is roughly the average human-demo action.")
            else:
                s = (f"The decoder is CONDITIONAL: a frozen {name} decoder trained on human demonstrations, "
                     f"a = tanh(f(z, cond)), where cond is {cond}. It sees this state itself, re-read "
                     + ("at every control step" if self.chunk == 1 else f"at the start of every {self.chunk}-step chunk")
                     + ", so the same z produces different joint targets in different states (e.g. depending on where "
                     "the hand and the object are). Think of z as choosing among the actions a human would take in the "
                     "current state, not as an absolute pose: z = 0 decodes to roughly the typical human action for the "
                     "current state, and the effect of each latent dimension can change as the state changes.")
            if kind == "vq" and getattr(r.vae, "snap", False):
                s += f" z is snapped to the nearest of {r.vae.K} codebook entries before decoding (a discrete action set)."
        s += (f" The latent space is whitened: z ~ N(0, I) (dimension {self.dim}) covers the range of human demo actions; "
              "values beyond about +-3 are out of distribution and decode unpredictably.")
        if self.chunk > 1:
            s += f" Each z decodes into a chunk of {self.chunk} consecutive actions (a short motion primitive)."
        return s

    def effects(self, task, cond, delta=2.0, top=3):
        """Which actuator groups move when z_i = +delta (vs z = 0) at conditioning state `cond`."""
        groups = JOINT_GROUPS[task]
        a0 = np.mean(self.decode(np.zeros(self.dim), cond), 0)
        lines = []
        for i in range(self.dim):
            e = np.zeros(self.dim)
            e[i] = delta
            da = np.mean(self.decode(e, cond), 0) - a0
            g = sorted(((n, da[a:b].mean()) for n, a, b in groups), key=lambda x: -abs(x[1]))[:top]
            lines.append(f"  z{i} = {delta:+.0f}: " + ", ".join(f"{n} {v:+.2f}" for n, v in g))
        return ("Effect of each latent dimension at the initial state (mean change of the normalized joint targets of "
                "each actuator group, top groups; the sign flips for negative z_i; effects change with the state for "
                "conditioned decoders):\n" + "\n".join(lines))


# --------------------------------------------------------------------------------------------------- the prompt
def ball_dropped(task, env, ec):
    """Relocate: the ball's centre is below the table top (z = 0; the ball rests at z = 0.035), i.e. it fell off."""
    thr = ec.get("ball_drop_z", -0.05)
    if task != "relocate" or thr is None:
        return False
    u = env.unwrapped
    return u.data.xpos[u.obj_body_id][2] < thr


def episode_len(ec):
    """Env time limit (episode_steps, default Adroit 200) capped by max_steps."""
    return min(ec.get("episode_steps") or 200, ec.get("max_steps") or 10 ** 9)


def system_prompt(cfg, task, dec, n_lat, hold, proprio_mode, proprio_dim, effects_text):
    p = cfg["prompt"]
    groups = state_groups(task, proprio_mode, proprio_dim)
    sec = n_lat * hold * DT
    s = [
        "You are controlling a simulated dexterous robot hand. You see camera images and state readings and you "
        "act by choosing latent action vectors for a learned action decoder.",
        "",
        "## Task",
        TASK_TEXT[task],
        "",
        "## Action space",
        dec.describe(task),
        "Decoded actions are joint position targets in [-1, 1] (normalized actuator range: -1 = lower joint limit, "
        "+1 = upper joint limit); the simulator's PD controllers track them.",
    ]
    if effects_text:
        s += ["", effects_text]
    else:
        s += ["", "## Learning the latent space",
              "You are not told what the individual latent dimensions do; find out by experimenting. For example, hold "
              "one dimension at +-2 with the others at 0 and watch how the arm, wrist and fingers move in the images and "
              "in the state (compare the previous and the current observation). The effect can depend on the current "
              "pose. Record what you learn about each dimension in its \"findings\" field and use it to steer toward the goal. The episode is long "
              "enough to spend some time exploring, but the goal is still the task."]
    if p.get("findings_max_words"):
        s += ["", "## Memory",
              "You do not see your earlier observations; your only long-term memory is \"findings\": one field per latent "
              f"dimension (z0 .. z{dec.dim - 1}) describing what that dimension does. Rewrite every field on every call "
              f"as a condensed description of at most {p['findings_max_words']} words: what moves (arm, wrist, which "
              "fingers), in which direction for positive and negative values, how strongly, and how it depends on the "
              "pose. Merge in what you just observed, drop what turned out to be wrong, and keep what is still true; "
              "write \"unknown\" for a dimension you have not tested yet. The findings are shown to you on the next call"
              + (" and carry over between episodes (the decoder and its latent space stay the same; the ball and "
                 "target positions change)" if p.get("carry_findings", True) else "") + "."]
    s += [
        "",
        "## Timing",
        f"The simulator runs at {1 / DT:.0f} control steps per second; an episode lasts {episode_len(cfg['env'])} steps"
        + (" and ends early, as a failure, if the ball falls off the table" if task == "relocate"
           and cfg["env"].get("ball_drop_z", -0.05) is not None else "") + ". "
        f"Each time you are called you output {n_lat} latent vector(s); each is held for {hold} step(s), so one response "
        f"controls the next {n_lat * hold} steps ({sec:.2f} s), after which you are called again with new observations.",
        "",
        "## State",
        f"The proprioceptive state ('{proprio_mode}', {proprio_dim}-D) is printed as named groups: "
        + ", ".join(f"{n} ({b - a})" for n, a, b in groups)
        + ". Joint angles are in radians; positions in meters (world frame)."
        + (f" Each state also has 'world:' positions in meters (world frame: x, y horizontal, z up; the table top is "
           "z = 0 for relocate): palm = the hand's grasp point in the palm, "
           + {"relocate": "ball = the ball's centre, target = the centre of the green target. Note that arm_xyz are "
                          "arm joint values, not the palm position.",
              "pen": "pen = the pen's centre.", "door": "handle = the door handle.",
              "hammer": "hammer = the hammer's centre, nail = the nail head."}[task]
           if cfg["observation"].get("world_positions", True) else ""),
        "",
        "## Response",
        "Your answer is a JSON object (its schema is enforced):",
        '  "observation": one or two sentences on what you see / what changed since last time,',
        *(['  "reflection": did your previous latents do what you expected? Compare your expectation (in your last plan) with '
           'what actually happened in the images and state. If it did not work, why not? What does that show about the '
           'effects of the latent dimensions?,'] if p.get("reflect", True) else []),
        '  "plan": short notes for your future self (current phase of the task, what you try next and what you expect '
        'those latents to do); it is shown to you on the next call,',
        f'  "findings": {{"z0": .., ..., "z{dec.dim - 1}": ..}}: for each latent dimension, what it does'
        + (f' (at most {p["findings_max_words"]} words each)' if p.get("findings_max_words") else '')
        + '; replaces the previous version, so carry over what is still true; it is shown to you on every call,',
        f'  "latents": {{"step_1": {{"z0": .., ..., "z{dec.dim - 1}": ..}}, ..., "step_{n_lat}": {{...}}}}: the {n_lat} latent '
        f"vector(s) to execute in order (step_k is held for env steps (k-1)*{hold} .. k*{hold}-1 of this response).",
    ]
    if p.get("extra_instructions"):
        s += ["", "## Additional instructions", p["extra_instructions"].strip()]
    return "\n".join(s)


def action_model(n_lat, dim, reflect=True):
    """Pydantic model of one agent answer, used as the structured-output schema for every backend.
    Structured outputs cannot constrain array lengths, so the exact (n_lat, dim) shape is spelled out as required keys:
    latents.step_1..step_{n_lat}, each with z0..z{dim-1}."""
    strict = ConfigDict(extra="forbid")  # -> additionalProperties: false on every object
    Latent = create_model("Latent", __config__=strict, **{f"z{i}": (float, ...) for i in range(dim)})
    Latents = create_model("Latents", __config__=strict, **{f"step_{k + 1}": (Latent, ...) for k in range(n_lat)})
    Findings = create_model("Findings", __config__=strict, **{
        f"z{i}": (str, Field(description=f"What latent dimension z{i} does (which joints move, direction for +/- values, "
                                          "strength, pose dependence), or 'unknown'.")) for i in range(dim)})
    return create_model(
        "AgentAction", __config__=strict,
        observation=(str, Field(description="What you see / what changed since the last call (1-2 sentences).")),
        **({"reflection": (str, Field(description="Did your last latents do what you expected? If not, why not, and what "
                                                  "does that show about the effects of the latent dimensions?"))}
           if reflect else {}),
        plan=(str, Field(description="Notes for your next call: task phase, what you try next and what you expect it to do.")),
        findings=(Findings, Field(description="Per latent dimension: what it does (replaces the previous version).")),
        latents=(Latents, Field(description=f"The {n_lat} latent vectors to execute, in order.")),
    )


def findings_dict(f, dim):
    """Findings as {z_i: text}: from the structured answer, a dict, or (legacy / initial_findings) a free-text string."""
    if f is None or f == "":
        return {}
    if hasattr(f, "model_dump"):
        f = f.model_dump()
    if isinstance(f, str):
        return {"notes": f}
    return {k: str(v) for k, v in f.items() if str(v).strip()}


def fmt_findings(f):
    return "\n".join(f"  {k}: {v}" for k, v in f.items())


def findings_words(f):
    return sum(len(v.split()) for v in f.values())


def latents_to_dict(Z):
    return {f"step_{k + 1}": {f"z{i}": float(v) for i, v in enumerate(z)} for k, z in enumerate(Z)}


def inline_schema(model):
    """JSON schema of a pydantic model with $refs inlined and titles dropped (for codex --output-schema)."""
    s = model.model_json_schema()
    defs = s.pop("$defs", {})

    def walk(x):
        if isinstance(x, dict):
            if "$ref" in x:
                x = {**defs[x["$ref"].split("/")[-1]], **{k: v for k, v in x.items() if k != "$ref"}}
            return {k: walk(v) for k, v in x.items() if k != "title"}
        return [walk(v) for v in x] if isinstance(x, list) else x

    return walk(s)


def demo_states(task, d, idx, u):
    """Load each stored demo state of one episode into the sim (from feat_priv = std obs + qpos + qvel + touch, so no
    raw D4RL file is needed). Relocate: the object anchor / target are recovered from the obs as in demos.py; pen: the
    goal orientation is rebuilt from the goal direction in the obs (the pen is symmetric about its axis)."""
    std_dim, nq, nv = d["feat_std"].shape[1], u.model.nq, u.model.nv
    P, O = d["feat_priv"][idx].astype(np.float64), d["feat_std"][idx].astype(np.float64)
    qpos, qvel = P[:, std_dim:std_dim + nq], P[:, std_dim + nq:std_dim + nq + nv]
    if task == "relocate":
        u.set_state(qpos[0], qvel[0])
        palm = u.data.site_xpos[u.S_grasp_site_id].copy()
        extra = dict(obj_pos=palm - O[0, 30:33] - qpos[0, 30:33], target_pos=palm - O[0, 33:36])
    else:
        from scipy.spatial.transform import Rotation as R

        q0 = u.model.body_quat[u.target_obj_body_id].copy()  # wxyz; current goal orientation and its direction:
        u.set_state(qpos[0], qvel[0])
        d0 = u._get_obs()[36:39].astype(np.float64)
        r0 = R.from_quat(q0[[1, 2, 3, 0]])
    for i in range(len(idx)):
        if task == "pen":
            g = O[i, 36:39] / np.linalg.norm(O[i, 36:39])
            q = (R.align_vectors([g], [d0 / np.linalg.norm(d0)])[0] * r0).as_quat()
            extra = dict(desired_orien=q[[3, 0, 1, 2]])
        u.set_env_state(dict(qpos=qpos[i], qvel=qvel[i], **extra))
        yield i


def build_demo(cfg, task, dec, proprio_mode, hold, size, camera, cache_dir, save_dir=None):
    """In-context demo: human demo episodes encoded into the latent space, plus camera images replayed from the stored
    demo states. Returns a list of prompt parts [("text", str) | ("image", png_bytes)]. With save_dir, also writes
    the demo exactly as the agent sees it (prompt.txt + images), the encoded latents (episode_<k>.npz) and a video
    of every demo episode (episode_<k>.mp4)."""
    dc = cfg["demo"]
    d = np.load(resolve(dc["npz"], cache_dir))
    groups = state_groups(task, proprio_mode, d[f"feat_{proprio_mode}"].shape[1])
    replayable = "feat_priv" in d.files  # Minari-converted demos (door / hammer) have no simulator state
    randomized = {"relocate": "ball and target positions are", "pen": "goal orientation is",
                  "door": "door position is", "hammer": "height of the nail board is"}[task]
    where = {"relocate": "the ball and target are", "pen": "the goal orientation is", "door": "the door handle is",
             "hammer": "the hammer and nail are"}[task]
    parts = [("text", (
        "## Example: a human demonstration encoded in your latent space\n"
        "This is a successful human teleoperation demo of the same task. Its actions were encoded with the decoder's "
        "encoder, so the z below are latents that (approximately) reproduce what the human did. "
        f"Do NOT copy these latents blindly: the {randomized} randomized every episode and differs from the demo, so "
        "replaying the demo latents will not reproduce its outcome in your episode"
        + (" (this decoder ignores the state, so a latent is an absolute arm/hand pose, which would be the wrong pose "
           "for your episode)" if dec.cond_mode == "none" else
           " (this decoder is conditional, so the same latent also decodes to a different action in your state)")
        + ". Use the demo for the overall strategy (the phases of the task and roughly how the latents change between "
        "them) and as hypotheses about what latent combinations do; then check those hypotheses by observing what your "
        f"own latents actually do, and adapt to where {where} in your episode."))]
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    for ep in dc["episodes"]:
        idx = np.where(d["episode"] == ep)[0]
        if len(idx) == 0:
            raise ValueError(f"demo episode {ep} not in {dc['npz']}")
        A, C, P = d["actions"][idx], d[f"feat_{dec.cond_mode}"][idx], d[f"feat_{proprio_mode}"][idx]
        H = dec.rep.base.chunk if isinstance(dec.rep, RepeatRep) else dec.chunk
        stride = dc.get("stride") or hold
        if dc.get("max_rows") and not dc.get("stride"):  # spread the rows over the whole demo (multiple of hold)
            stride = hold * max(1, int(np.ceil(len(idx) / (dc["max_rows"] * hold))))
        ts = np.arange(0, len(idx), stride)
        if dc.get("max_rows"):
            ts = ts[: dc["max_rows"]]
        Aw = np.stack([A[np.minimum(np.arange(t, t + H), len(A) - 1)].reshape(-1) for t in ts])
        Z = dec.encode(Aw, C[ts])
        n_img, use_world = dc.get("images", 0), cfg["observation"].get("world_positions", True)
        img_parts, W = [], {}
        if not replayable:  # world positions straight from the standard observation; no images / video
            O = d["feat_std"][idx]
            sl = {"door": {"palm": (29, 32), "handle": (32, 35)},
                  "hammer": {"palm": (33, 36), "hammer": (36, 39), "nail": (42, 45)}}[task]
            W = {t: {k: O[t, a:b] for k, (a, b) in sl.items()} for t in range(len(idx))}
        elif n_img or save_dir or use_world:
            env = make_env(task, render=camera is None, width=size, height=size)
            env.reset(seed=0)
            cam = Camera(env, size, camera)
            want = set(np.linspace(0, len(idx) - 1, n_img).astype(int).tolist()) if n_img else set()
            frames = []
            for t in demo_states(task, d, idx, env.unwrapped):
                W[t] = world_positions(task, env.unwrapped)
                if save_dir or t in want:
                    frames.append(cam())
                if t in want:
                    img_parts += [("text", f"Demo episode {ep}, camera at t={t}:"), ("image", png_bytes(frames[-1]))]
            env.close()
            if save_dir:
                import imageio.v2 as imageio

                imageio.mimsave(os.path.join(save_dir, f"episode_{ep}.mp4"), frames, fps=cfg["logging"].get("video_fps", 50))
        rows = [f"t={t:3d} | state: {fmt_state(P[t], groups)}" + (f" | {fmt_world(W[t])}" if use_world else "")
                + f" | z={fmt_vec(z)}" for t, z in zip(ts, Z)]
        parts.append(("text", f"### Demo episode {ep} ({len(idx)} steps; a row every {stride} steps, z = the latent "
                      "for the chunk of steps starting there)\n" + "\n".join(rows)))
        parts += img_parts
        if save_dir:
            extra = {f"world_{k}": np.stack([W[t][k] for t in range(len(idx))]) for k in W[0]} if W else {}
            np.savez(os.path.join(save_dir, f"episode_{ep}.npz"), t=ts, z=Z, state=P[ts], state_all=P, actions=A,
                     cond=C, proprio_mode=proprio_mode, cond_mode=dec.cond_mode, **extra)
    if save_dir:
        _dump_prompt(os.path.join(save_dir, "prompt"), parts)
    return parts


def build_step_prompt(cfg, task, t, call_idx, n_lat, dec, groups, cur_frame, cur_state, cur_world, frames, hist, prev,
                      findings="", last=None):
    """last: the observation at the previous call (t, frame, state, world) and the latents executed since then."""
    oc = cfg["observation"]
    use_world = oc.get("world_positions", True)
    parts = [("text", f"## Call {call_idx}, env step t={t}")]
    if findings:
        parts.append(("text", "Your findings so far (what each latent dimension does)"
                      + (" (carried over from your earlier episodes)" if prev is None else "") + ":\n" + fmt_findings(findings)))
    if prev is not None:
        parts.append(("text", f"Your plan at the previous call: {prev.plan}"))
    hc = oc["history"]
    if hc["length"] and hist:
        sel = [h for h in hist if (t - h["t"]) % hc["stride"] == 0 and 0 < t - h["t"] <= hc["length"] * hc["stride"]]
        if sel:
            rows = []
            for h in sel:
                r = f"t={h['t']:3d} | state: {fmt_state(h['state'], groups)}"
                if use_world:
                    r += " | " + fmt_world({k[6:]: v for k, v in h.items() if k.startswith("world_")})
                r += f" | z={fmt_vec(h['z'])}"
                if oc.get("show_reward"):
                    r += f" | reward={h['reward']:.2f}"
                rows.append(r)
            parts.append(("text", f"### History (every {hc['stride']} steps; state before the step, z executed at that step)\n"
                          + "\n".join(rows)))
    pc = oc["past_images"]
    if pc["count"]:
        ts = [t - k * pc["stride"] for k in range(pc["count"], 0, -1) if t - k * pc["stride"] >= 0]
        if ts:
            parts.append(("text", "### Past camera images (oldest first)"))
            for tt in ts:
                parts += [("text", f"t={tt}:"), ("image", png_bytes(frames[tt]))]
    if last is not None and oc.get("last_observation", True):
        parts.append(("text", f"### Previous observation (t={last['t']}, at your previous call)"))
        if oc.get("current_image", True):
            parts.append(("image", png_bytes(last["frame"])))
        parts.append(("text", f"state: {fmt_state(last['state'], groups, oc.get('decimals', 3))}"))
        if use_world:
            parts.append(("text", fmt_world(last["world"], oc.get("decimals", 3))))
        parts.append(("text", f"Latents executed since then ({len(last['latents'])} latents over {t - last['t']} steps): "
                      + "; ".join(f"step_{k + 1}={fmt_vec(z)}" for k, z in enumerate(last["latents"]))))
    parts.append(("text", f"### Current observation (t={t})"))
    if oc.get("current_image", True):
        parts.append(("image", png_bytes(cur_frame)))
    parts.append(("text", f"state: {fmt_state(cur_state, groups, oc.get('decimals', 3))}"))
    if use_world:
        parts.append(("text", fmt_world(cur_world, oc.get("decimals", 3))))
    if oc.get("show_reward") and hist:
        parts.append(("text", f"episode return so far: {sum(h['reward'] for h in hist):.2f}; "
                      f"steps at goal so far: {sum(h['success'] for h in hist)}"))
    if prev is not None and cfg["prompt"].get("reflect", True):
        parts.append(("text", "Before choosing new latents, reflect: did your last latents do what you expected (see your "
                      "plan above)? Compare the previous and current observations. If it did not work, why not? What does that show "
                      "about the effects of the latent dimensions? Write this in \"reflection\" and update the \"findings\" of the dimensions concerned."))
    parts.append(("text", f"Output {n_lat} latent vector(s) of dimension {dec.dim} as JSON."))
    return parts


# ---------------------------------------------------------------------------------------------------- backends
class AgentError(RuntimeError):
    pass


class ClaudeAgent:
    def __init__(self, cfg):
        import anthropic

        self.anthropic, self.cfg = anthropic, cfg
        self.client = anthropic.Anthropic(max_retries=cfg.get("max_retries", 4), timeout=cfg.get("timeout", 600))

    def __call__(self, system, static_parts, parts, model):
        c = self.cfg
        blocks = [self._block(p) for p in static_parts]
        if blocks:  # cache system + demo (identical on every call); the per-step content follows the breakpoint
            blocks[-1]["cache_control"] = {"type": "ephemeral"}
        sys_block = {"type": "text", "text": system}
        if not blocks:
            sys_block["cache_control"] = {"type": "ephemeral"}
        blocks += [self._block(p) for p in parts]
        # structured outputs: the SDK turns `model` into output_config.format and validates the reply against it
        kw = dict(model=c["model"], max_tokens=c.get("max_tokens", 16000), system=[sys_block],
                  messages=[{"role": "user", "content": blocks}], output_format=model)
        if c.get("effort"):
            kw["output_config"] = {"effort": c["effort"]}
        if c.get("thinking"):
            kw["thinking"] = {"type": c["thinking"]}
            if c.get("thinking_display"):  # "summarized" returns readable reasoning summaries (default: omitted)
                kw["thinking"]["display"] = c["thinking_display"]
        A = self.anthropic
        try:
            if c.get("fallbacks"):
                r = self.client.beta.messages.parse(**kw, betas=["server-side-fallback-2026-07-01"], fallbacks=c["fallbacks"])
            else:
                r = self.client.messages.parse(**kw)
        except (A.BadRequestError, A.AuthenticationError, A.PermissionDeniedError, A.NotFoundError):
            raise  # configuration problems: stop the run
        except (A.RateLimitError, A.APIStatusError, A.APIConnectionError) as e:  # already retried by the SDK
            raise AgentError(f"{type(e).__name__}: {e}") from e
        except ValidationError as e:  # only possible on refusal / truncation, checked below otherwise
            raise AgentError(f"answer does not match the schema: {e}") from e
        if r.stop_reason == "refusal":
            raise AgentError(f"refusal: {getattr(r.stop_details, 'category', None)}")
        if r.stop_reason == "max_tokens":
            raise AgentError("hit max_tokens before finishing the JSON answer (raise agent.max_tokens)")
        if r.parsed_output is None:
            raise AgentError(f"no structured output (stop_reason={r.stop_reason})")
        u = r.usage
        info = dict(input=u.input_tokens, output=u.output_tokens, cache_read=u.cache_read_input_tokens or 0,
                    cache_write=u.cache_creation_input_tokens or 0, model=r.model)
        thinking = [b.thinking for b in r.content if b.type == "thinking" and b.thinking]
        if thinking:
            info["thinking"] = "\n\n".join(thinking)
        return r.parsed_output, info

    @staticmethod
    def _block(p):
        if p[0] == "text":
            return {"type": "text", "text": p[1]}
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                            "data": base64.standard_b64encode(p[1]).decode()}}


class ClaudeCodeAgent:
    """Claude through the Claude Code CLI in headless mode (`claude -p`), so it runs on a Claude subscription
    (claude.ai login) instead of API credits. Stateless: one CLI process per decision, no tools, no session
    persistence, run from an empty temp dir with no settings files / MCP servers loaded. The images go in as base64
    content blocks of one stream-json user message; the answer comes back as structured output (--json-schema)."""

    def __init__(self, cfg, work_dir):
        import glob
        import shutil

        self.cfg, self.work_dir = cfg, work_dir
        b = cfg.get("claude_bin") or shutil.which("claude")
        if not b:  # the CLI bundled with the VS Code extension
            found = sorted(glob.glob(os.path.expanduser("~/.vscode*/extensions/anthropic.claude-code-*/resources/native-binary/claude")))
            b = found[-1] if found else None
        if not b:
            raise RuntimeError("Claude Code CLI not found: install it or set agent.claude_bin")
        self.bin = b
        self.workspace = None   # agent.tools: the caller sets the prepared workspace (latact/skill_lib.py) per call

    def __call__(self, system, static_parts, parts, model):
        c = self.cfg
        msg = {"type": "user", "message": {"role": "user", "content": [ClaudeAgent._block(p) for p in static_parts + parts]}}
        tools = bool(c.get("tools")) and self.workspace is not None
        cmd = [self.bin, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--no-session-persistence", "--setting-sources", "project", "--strict-mcp-config",
               "--system-prompt", system, "--json-schema", json.dumps(inline_schema(model))]
        if tools:  # rollout analysis: read the workspace, run the library's tools (sandboxed), add tools / notes
            from latact import skill_lib

            # no auto-memory: the user's memory for this repo must not leak into (or be written by) the agents
            cmd += ["--settings", json.dumps({"autoMemoryEnabled": False})]
            cmd += ["--tools", "Read,Grep,Glob,Bash,Write,Edit,Skill", "--permission-mode", "dontAsk",
                    "--allowedTools", *skill_lib.allowed_tools(), "--max-turns", str(c.get("max_turns", 30))]
        else:
            cmd += ["--tools", ""]
        if c.get("model"):
            cmd += ["--model", c["model"]]
        if c.get("effort"):
            cmd += ["--effort", c["effort"]]
        with (contextlib.nullcontext(self.workspace) if tools else tempfile.TemporaryDirectory(dir=self.work_dir)) as d:
            env = skill_lib.agent_env(d) if tools else None
            try:
                p = subprocess.run(cmd, input=json.dumps(msg) + "\n", text=True, capture_output=True, cwd=d,
                                   timeout=c.get("timeout", 600), env=env)
            except subprocess.TimeoutExpired as e:
                raise AgentError("claude -p timed out") from e
        thinking, result, last_text = [], None, ""
        tool_log = []
        for line in p.stdout.splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") == "assistant":
                for b in e["message"]["content"]:
                    if b.get("type") == "tool_use" and b.get("name") != "StructuredOutput":
                        inp = b.get("input") or {}
                        tool_log.append(dict(tool=b.get("name"), arg=str(inp.get("command") or inp.get("file_path")
                                                                         or inp.get("skill") or inp.get("pattern") or "")[:300]))
                thinking += [b.get("thinking", "") for b in e["message"]["content"] if b.get("type") == "thinking" and b.get("thinking")]
                texts = [b.get("text") or json.dumps(b.get("input")) for b in e["message"]["content"]
                         if b.get("type") in ("text", "tool_use")]
                if texts:
                    last_text = "last answer: " + " ".join(t for t in texts if t)[:1500]
            elif e.get("type") == "result":
                result = e
        if result is None or result.get("is_error") or result.get("structured_output") is None:
            # the reason: the result text / errors list, else the last assistant text, else stderr (not the usage dump)
            r = result or {}
            detail = r.get("result") or "; ".join(map(str, r.get("errors") or [])) or last_text or p.stderr[-2000:] \
                or p.stdout[-500:]
            raise AgentError(f"claude -p failed (code {p.returncode}, {(result or {}).get('subtype')}): {detail}")
        u = result.get("usage") or {}
        info = dict(input=u.get("input_tokens", 0), output=u.get("output_tokens", 0),
                    cache_read=u.get("cache_read_input_tokens", 0), cache_write=u.get("cache_creation_input_tokens", 0),
                    api_equiv_usd=result.get("total_cost_usd", 0.0), model=c.get("model") or "claude-code-default",
                    turns=result.get("num_turns"), tool_calls=len(tool_log))
        if tools:
            info["tool_log"] = tool_log
        if thinking:
            info["thinking"] = "\n\n".join(thinking)
        try:
            return model.model_validate(result["structured_output"]), info
        except ValidationError as e:
            raise AgentError(f"claude -p answer does not match the schema: {e}") from e


class CodexAgent:
    """Runs `codex exec` once per decision (stateless, ephemeral, read-only sandbox). Images go in with -i in prompt
    order; the prompt refers to them as 'attached image #k'."""

    def __init__(self, cfg, work_dir):
        self.cfg, self.work_dir = cfg, work_dir

    def __call__(self, system, static_parts, parts, model):
        c = self.cfg
        with tempfile.TemporaryDirectory(dir=self.work_dir) as d:
            text, imgs = [system, "", "Answer directly with the JSON object; do not run any commands or edit files."], []
            for p in static_parts + parts:
                if p[0] == "text":
                    text.append(p[1])
                else:
                    imgs.append(os.path.join(d, f"img_{len(imgs) + 1:03d}.png"))
                    open(imgs[-1], "wb").write(p[1])
                    text.append(f"[attached image #{len(imgs)}]")
            schema_path, out_path = os.path.join(d, "schema.json"), os.path.join(d, "answer.json")
            json.dump(inline_schema(model), open(schema_path, "w"))  # structured output, enforced by codex
            cmd = [c.get("codex_bin", "codex"), "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only",
                   "-C", d, "--color", "never", "--output-schema", schema_path, "-o", out_path]
            if c.get("model"):
                cmd += ["-m", c["model"]]
            if c.get("effort"):
                cmd += ["-c", f'model_reasoning_effort="{c["effort"]}"']
            cmd += list(c.get("codex_args") or [])
            if imgs:
                cmd += ["-i", *imgs]  # last: -i takes a variable number of files; the prompt comes on stdin
            try:
                p = subprocess.run(cmd, input="\n".join(text), text=True, capture_output=True, timeout=c.get("timeout", 600))
            except subprocess.TimeoutExpired as e:
                raise AgentError("codex exec timed out") from e
            if p.returncode != 0 or not os.path.exists(out_path):
                raise AgentError(f"codex exec failed (code {p.returncode}): {p.stderr[-2000:]}")
            ans = open(out_path).read().strip()
        try:
            return model.model_validate_json(ans), {"model": c.get("model") or "codex-default"}
        except ValidationError as e:
            raise AgentError(f"codex answer does not match the schema: {e}\n{ans[:500]}") from e


class FileAgent:
    """Human / external-agent in the loop: writes <work_dir>/pending/call_XXX.txt (+ images) and waits until
    call_XXX.answer.json appears there. The answer is validated against the same schema as the LLM backends
    (written to pending/schema.json); for hand-written answers "latents" may also be a plain list of lists."""

    def __init__(self, cfg, work_dir):
        self.cfg, self.dir, self.n = cfg, os.path.join(work_dir, "pending"), 0
        os.makedirs(self.dir, exist_ok=True)

    def __call__(self, system, static_parts, parts, model):
        prefix = os.path.join(self.dir, f"call_{self.n:03d}")
        self.n += 1
        if self.n == 1:
            json.dump(inline_schema(model), open(os.path.join(self.dir, "schema.json"), "w"), indent=1)
        _dump_prompt(prefix, (static_parts if self.n == 1 else []) + parts, system if self.n == 1 else None)
        ans_path = prefix + ".answer.json"
        print(f"  waiting for {ans_path}", flush=True)
        t0 = time.time()
        while not os.path.exists(ans_path):
            if time.time() - t0 > self.cfg.get("timeout", 600):
                raise AgentError(f"no answer at {ans_path}")
            time.sleep(self.cfg.get("poll_s", 1.0))
        time.sleep(0.2)
        try:
            ans = json.load(open(ans_path))
            if isinstance(ans, dict):
                f = ans.get("findings") or {}
                ans["findings"] = {f"z{i}": str(f.get(f"z{i}", "unknown")) if isinstance(f, dict) else "unknown"
                                   for i in range(len(model.model_fields["findings"].annotation.model_fields))}
                ans.setdefault("reflection", "")
            if isinstance(ans, dict) and isinstance(ans.get("latents"), list):
                ans["latents"] = latents_to_dict(ans["latents"])
            return model.model_validate(ans), {}
        except (json.JSONDecodeError, ValidationError) as e:
            raise AgentError(f"bad answer in {ans_path}: {e}") from e


class FixedAgent:
    """zero: z = 0 (decoder prior mean); random: z ~ N(0, sigma^2). No LLM."""

    def __init__(self, kind, n_lat, dim, sigma=1.0, seed=0):
        self.kind, self.n_lat, self.dim, self.sigma = kind, n_lat, dim, sigma
        self.rng = np.random.RandomState(seed)

    def __call__(self, system, static_parts, parts, model):
        z = np.zeros((self.n_lat, self.dim)) if self.kind == "zero" else self.sigma * self.rng.randn(self.n_lat, self.dim)
        ans = {"observation": "", "reflection": "", "plan": self.kind, "findings": {f"z{i}": "" for i in range(self.dim)},
               "latents": latents_to_dict(z)}
        return model.model_validate({k: v for k, v in ans.items() if k in model.model_fields}), {}


def make_agent(cfg, n_lat, dim, work_dir):
    ac = cfg["agent"]
    if ac["backend"] == "claude":
        return ClaudeAgent(ac)
    if ac["backend"] == "claude_code":
        return ClaudeCodeAgent(ac, work_dir)
    if ac["backend"] == "codex":
        return CodexAgent(ac, work_dir)
    if ac["backend"] == "file":
        return FileAgent(ac, work_dir)
    if ac["backend"] in ("zero", "random"):
        return FixedAgent(ac["backend"], n_lat, dim, ac.get("sigma", 1.0), cfg["env"]["seed"])
    raise ValueError(f"unknown agent.backend {ac['backend']}")


def latents_array(ans, n_lat, dim, clip):
    """Validated answer -> (n_lat, dim) array (shape guaranteed by the schema); returns (Z, list of warnings)."""
    warn, d = [], ans.latents.model_dump()
    Z = np.array([[d[f"step_{k + 1}"][f"z{i}"] for i in range(dim)] for k in range(n_lat)], np.float64)
    if not np.isfinite(Z).all():
        warn.append("non-finite latents replaced by 0")
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    if clip and np.abs(Z).max() > clip:
        warn.append(f"clipped latents to +-{clip}")
        Z = np.clip(Z, -clip, clip)
    return Z, warn


# --------------------------------------------------------------------------------------------------- main loop
def run_episode(cfg, ep, dec, agent, system, static_parts, out_dir, findings=None):
    """Runs one episode; returns (result dict, the agent's final findings, to carry into the next episode)."""
    task, ec, cc, oc = cfg["env"]["task"], cfg["env"], cfg["control"], cfg["observation"]
    n_lat, hold = cc["latents_per_call"], cc["hold_steps"]
    proprio_mode = oc["proprio_mode"]
    ep_dir = os.path.join(out_dir, f"ep_{ep:03d}")
    os.makedirs(os.path.join(ep_dir, "prompts"), exist_ok=True)
    env = make_env(task, proprio_mode, dec.cond_mode, render=ec.get("camera") is None,
                   width=ec["image_size"], height=ec["image_size"],
                   **({"max_episode_steps": ec["episode_steps"]} if ec.get("episode_steps") else {}))
    cam = Camera(env, ec["image_size"], ec.get("camera"))
    o, _ = env.reset(seed=ec["seed"] + ep)
    groups = state_groups(task, proprio_mode, len(o["policy"]))
    frames, hist = [cam()], []
    t = ret = goal = calls = errors = consecutive_errors = 0
    prev, last_Z, done, end_reason, last = None, np.zeros((n_lat, dec.dim)), False, None, None
    schema = action_model(n_lat, dec.dim, cfg["prompt"].get("reflect", True))  # structured-output schema with the exact latent shape
    usage_tot = {}
    max_steps = ec.get("max_steps") or 10 ** 9
    log = open(os.path.join(ep_dir, "calls.jsonl"), "w")
    trace = open(os.path.join(ep_dir, "trace.md"), "w")
    trace.write(f"# {task}, episode {ep} (seed {ec['seed'] + ep}), {cfg['agent']['backend']} {cfg['agent'].get('model') or ''}\n\n")
    findings = findings_dict(findings, dec.dim)
    t0 = time.time()
    while not done and t < max_steps:
        cur = dict(t=t, frame=frames[-1], state=o["policy"].copy(), world=world_positions(task, env.unwrapped))
        parts = build_step_prompt(cfg, task, t, calls, n_lat, dec, groups, cur["frame"], cur["state"], cur["world"],
                                  frames, hist, prev, findings, last)
        if cfg["logging"].get("save_prompts", True):
            first = calls == 0 and ep == 0  # the system prompt + demo are identical on every call: dump them once
            _dump_prompt(os.path.join(ep_dir, "prompts", f"call_{calls:03d}"), (static_parts if first else []) + parts,
                         system if first else None)
        rec = dict(call=calls, t=t)
        tc = time.time()
        try:
            ans, usage = agent(system, static_parts, parts, schema)
            Z, warn = latents_array(ans, n_lat, dec.dim, cc.get("z_clip"))
            prev, last_Z, consecutive_errors, findings = ans, Z, 0, findings_dict(ans.findings, dec.dim)
            rec.update(thinking=usage.pop("thinking", None), observation=ans.observation, reflection=getattr(ans, "reflection", None), plan=ans.plan, findings=findings,
                       warnings=warn, usage=usage)
            for k, v in usage.items():
                if isinstance(v, (int, float)):
                    usage_tot[k] = usage_tot.get(k, 0) + v
        except AgentError as e:
            errors += 1
            consecutive_errors += 1
            Z = last_Z if cc.get("on_error", "repeat") == "repeat" else np.zeros((n_lat, dec.dim))
            rec["error"] = str(e)
            print(f"  [ep {ep} t={t}] agent error: {e}", flush=True)
            if consecutive_errors >= cc.get("max_consecutive_errors", 3):
                raise RuntimeError(f"{consecutive_errors} consecutive agent errors, last: {e}") from e
        rec.update(latency_s=round(time.time() - tc, 2), latents=np.round(Z, 4).tolist(),
                   findings_words=findings_words(findings))
        last = dict(cur, latents=Z)
        calls += 1
        for z in Z:
            queue, k = [], 0
            while k < hold and not done and t < max_steps:
                if not queue:  # (re)decode with the current conditioning state
                    queue = dec.decode(z, o["cond"])
                state, act, world = o["policy"].copy(), queue.pop(0), world_positions(task, env.unwrapped)
                o, r, term, trunc, info = env.step(act)
                ret += r
                goal += info["success"]
                if ball_dropped(task, env, ec):
                    term, end_reason = True, "ball fell off the table"
                hist.append(dict(t=t, z=z, state=state, action=act, call=calls - 1, reward=float(r),
                                 success=float(info["success"]), **{f"world_{k}": v for k, v in world.items()}))
                frames.append(cam())
                t, k, done = t + 1, k + 1, term or trunc
            if done:
                break
        rec.update(t_end=t, ret=round(float(ret), 3), goal_steps=int(goal), **({"end": end_reason} if end_reason else {}))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        trace.write(_trace_entry(rec))
        trace.flush()
        if cfg["logging"].get("verbose", True):
            print(f"  [ep {ep}] call {calls - 1:3d} t={t:3d} ret={ret:8.2f} goal={int(goal):3d} "
                  f"({rec['latency_s']:.1f}s) {str(rec.get('plan') or rec.get('error', ''))[:100]}", flush=True)
    log.close()
    trace.close()
    H = {k: np.array([h[k] for h in hist]) for k in hist[0]} if hist else {}
    np.savez(os.path.join(ep_dir, "rollout.npz"), **H)  # per env step: t, z, state (before the step), action, call, ...
    if cfg["logging"].get("video", True):
        import imageio.v2 as imageio

        imageio.mimsave(os.path.join(ep_dir, "video.mp4"), frames, fps=cfg["logging"].get("video_fps", 50))
    env.close()
    if end_reason:
        print(f"  [ep {ep}] episode ended at t={t}: {end_reason}", flush=True)
    res = dict(episode=ep, seed=ec["seed"] + ep, steps=t, end=end_reason or "time limit", ret=float(ret), goal_steps=int(goal),
               success=bool(goal > SUCCESS_STEPS[task]), any_success=bool(goal > 0), calls=calls, errors=errors,
               wall_s=round(time.time() - t0, 1), usage=usage_tot, final_findings=findings)
    json.dump(res, open(os.path.join(ep_dir, "result.json"), "w"), indent=1)
    return res, findings


def _trace_entry(rec):
    """One call of the agent as markdown: reasoning (summarized thinking), observation, plan, latents, outcome."""
    s = [f"## Call {rec['call']}: steps {rec['t']}-{rec['t_end'] - 1} ({rec['latency_s']:.1f} s)"]
    if rec.get("error"):
        s.append(f"**Error:** {rec['error']} (executed the fallback latents)")
    if rec.get("thinking"):
        s.append("**Reasoning:**\n\n" + "\n".join("> " + line for line in rec["thinking"].splitlines()))
    for k in ("observation", "reflection", "findings", "plan"):
        if rec.get(k):
            v = rec[k]
            s.append(f"**{k.capitalize()}:**" + ("\n" + "\n".join(f"- {a}: {b}" for a, b in v.items())
                                                 if isinstance(v, dict) else f" {v}"))
    s.append("**Latents:**\n" + "\n".join(f"- step_{i + 1}: {fmt_vec(z)}" for i, z in enumerate(rec["latents"])))
    s.append(f"**After:** return {rec['ret']:.2f}, steps at goal {rec['goal_steps']}"
             + (f". **Episode ended: {rec['end']}**" if rec.get("end") else ""))
    return "\n\n".join(s) + "\n\n"


def _dump_prompt(prefix, parts, system=None):
    lines, k = ([f"===== SYSTEM =====\n{system}\n===== USER ====="] if system else []), 0
    for p in parts:
        if p[0] == "text":
            lines.append(p[1])
        else:
            open(f"{prefix}_img{k}.png", "wb").write(p[1])
            lines.append(f"[image {os.path.basename(prefix)}_img{k}.png]")
            k += 1
    open(prefix + ".txt", "w").write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="latact/configs/llm_agent.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config entries, e.g. agent.backend=codex")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_dotted(cfg, k, v)
    torch.set_num_threads(cfg.get("torch_threads", 1))

    task, ec, cc, oc, rc = cfg["env"]["task"], cfg["env"], cfg["control"], cfg["observation"], cfg["decoder"]
    cache = rc.get("cache_dir")
    out = cfg["logging"]["out_dir"].format(task=task, backend=cfg["agent"]["backend"], time=time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"), sort_keys=False)

    probe = make_env(task, oc["proprio_mode"], "none")
    act_dim = probe.action_space.shape[0]
    o0, _ = probe.reset(seed=ec["seed"])
    proprio_dim = len(o0["policy"])
    probe.close()

    dec = Decoder(resolve(rc["checkpoint"], cache), act_dim, rc.get("repeat", 1))
    n_lat, hold = cc["latents_per_call"], cc["hold_steps"]
    if dec.chunk > 1 and hold % dec.chunk:
        print(f"warning: hold_steps={hold} is not a multiple of the decoder chunk {dec.chunk}; chunks get cut short")
    effects = None
    if rc.get("describe_latents", True) and not isinstance(dec.rep, IdentityRep):
        env = make_env(task, "std", dec.cond_mode)
        oc0, _ = env.reset(seed=ec["seed"])
        effects = dec.effects(task, oc0["cond"])
        env.close()
    system = system_prompt(cfg, task, dec, n_lat, hold, oc["proprio_mode"], proprio_dim, effects)
    static_parts = []
    if cfg["demo"].get("enabled"):
        static_parts = build_demo(cfg, task, dec, oc["proprio_mode"], hold, ec["image_size"], ec.get("camera"), cache,
                                  save_dir=os.path.join(out, "demo") if cfg["logging"].get("save_demo", True) else None)
    agent = make_agent(cfg, n_lat, dec.dim, out)
    print(f"task={task} decoder={rc['checkpoint']} (dim {dec.dim}, cond {dec.cond_mode}, chunk {dec.chunk}) "
          f"backend={cfg['agent']['backend']} {cfg['agent'].get('model') or ''} -> {out}", flush=True)

    results, findings = [], cfg["prompt"].get("initial_findings") or ""
    for ep in range(ec["episodes"]):
        r, carried = run_episode(cfg, ep, dec, agent, system, static_parts, out,
                                 findings if cfg["prompt"].get("carry_findings", True) else None)
        findings = carried
        results.append(r)
        print(f"episode {ep}: success={r['success']} goal_steps={r['goal_steps']} return={r['ret']:.1f} "
              f"calls={r['calls']} errors={r['errors']} ({r['wall_s']}s)", flush=True)
        summary = dict(task=task, backend=cfg["agent"]["backend"], model=cfg["agent"].get("model"),
                       decoder=rc["checkpoint"], episodes=len(results),
                       success=float(np.mean([x["success"] for x in results])),
                       any_success=float(np.mean([x["any_success"] for x in results])),
                       mean_return=float(np.mean([x["ret"] for x in results])), results=results)
        json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"success {summary['success']:.2f}  any-step success {summary['any_success']:.2f}  "
          f"mean return {summary['mean_return']:.1f}  ({len(results)} episodes) -> {out}")


if __name__ == "__main__":
    main()
