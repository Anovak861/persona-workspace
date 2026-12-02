# Archive

Code for the experiments before the distillation work: SFT/DPO side-cars on OLMo-2 1B and OLMoE, the LoRA and
global-workspace arms, the persona experiments (persona space, freezing, jailbreaks, auditing), RL, the open
questions (drift, known entities, user modelling, introspection), role spaces, constrained writes, natural-language
autoencoders and J-lens. [NOTEBOOK.md](../NOTEBOOK.md) describes each experiment and its result.

These files are kept for reference, not maintained. They import modules that moved here from `persona_ws/`
(`workspace`, `nla`, `jlens`, `probes`, `rl_envs`, `roles`) and expect the old layout, so they won't run from this
directory. To run one, check out commit `4036f18`, the last commit before the move, where everything is in place.

```
scripts/      experiment scripts (training, evals, analyses)
slurm/        job scripts; launch_followups.sh and backlog.sh queued most of the follow-up programme
persona_ws/   modules used only by these experiments
tests/        tests for the workspace arm and side-car DPO
```
