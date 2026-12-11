# LLM and coding agents (Natasha Yang)

## LLM agent in latent action space (`latact/llm_agent.py`)
An LLM (Claude via the Anthropic API, or Codex via `codex exec`) drives the hand by emitting latent actions z that a
frozen decoder from `reps/` turns into joint targets. Each call it gets the current camera image + proprio state,
sparsely sampled past images, a subsampled (state, z) history, its own notes from the last call, and optionally a human
demo encoded into the same latent space (in-context example). Everything is configured in `latact/configs/llm_agent.yaml`
(decoders and demos can be `hf://theOman/CSC2626_Project/...` paths).

Both agent commands use Pydantic 2 and PyYAML. The default checkpoint and demo paths also use Hugging Face Hub.
Use `uv pip` in the uv environment or `python -m pip` in the Conda environment.

```bash
uv pip install 'pydantic>=2' pyyaml huggingface-hub
uv pip install anthropic       # claude backend; credentials from ANTHROPIC_API_KEY or `ant auth login`
python -m latact.llm_agent --config latact/configs/llm_agent.yaml
python -m latact.llm_agent --set agent.backend=claude_code   # Claude subscription via `claude -p` (no API key)
python -m latact.llm_agent --set agent.backend=codex agent.model=null env.episodes=1   # Codex CLI login
python -m latact.llm_agent --set agent.backend=file    # you (or any agent) answer runs_llm/.../pending/call_XXX.answer.json
python -m latact.llm_agent --set agent.backend=zero    # z = 0 decoder-prior baseline, no LLM
```
Outputs in `runs_llm/<task>_<backend>_<time>/`: `demo/` (the in-context demo as the agent saw it, its encoded latents and a
replay video), and per episode `ep_XXX/trace.md` (Claude's summarized reasoning, observation, plan and latents for every
call), `calls.jsonl`, `rollout.npz` (per-step state, z, action, reward), `video.mp4`, `prompts/`.

## Coding agent: LLM-written policy with direct joint control (`latact/code_agent.py`)
Code as policy for Relocate and Hammer (`env.task`). The LLM writes `policy(obs, t, mem)`, which commands every
actuator directly (arm, wrist, fingers, thumb: 30 for Relocate, 26 for Hammer), with no decoder. `obs` holds the hand
joint angles and velocities, plus world positions:
- Relocate: the palm, ball and target
- Hammer: the palm, the hammer (position, rotation, head), the nail head, its goal and the nail depth

The namespace provides these helpers:
- `to_action` (joint targets -> action; it inverts the arm's 500/200 servo gains and compensates gravity)
- `palm_fk` (palm forward kinematics, for IK)
- optionally `DMP` plus `PRIMS`, primitives fit to the human demos (`latact/dmp.py`): grasp / carry for Relocate,
  reach / grasp / swing for Hammer

Task-specific parts (observations, prompt sections, statistics) are in `latact/code_tasks.py`. In Hammer, an episode
where the hand touches the nail counts as a failure (`env.require_tool`).

The code runs closed-loop in subprocesses. Its success rate, per-episode statistics, tracebacks and a trajectory
table go back to the LLM, which revises the code. The best iteration is then scored on held-out seeds.
```bash
python -m latact.code_agent --config latact/configs/code_agent.yaml                 # claude_code backend
python -m latact.code_agent --set policy_api.dmp=false                              # raw joints only (ablation)
python -m latact.code_agent --set env.task=hammer                                   # Hammer (demos: data/hammer_human.npz)
python -m latact.code_agent --eval_only runs_code/<run>/best_policy.py              # re-score a policy, no LLM
python -m latact.code_agent --resume runs_code/<run>                                # continue an interrupted run
```
Outputs go to `runs_code/<task>_<backend>_<dmp>_<time>/`:
- `summary.json`: train success per iteration, plus test success, any-step success and return
- `iter_XX/`: prompt, answer, `policy.py`, feedback, eval
- `best_policy.py`, `test_eval.json`, `videos/`

The generated code is not sandboxed: it runs in a child process with a timeout.
