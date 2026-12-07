# Persona workspace

Can the persona that post-training gives a language model live in a small, separate module on top of a
frozen pretrained base, where it can be more easily read, switched off and swapped?

This repo trains such a module: a **side-car**, a narrow stream that reads the frozen base's residual stream after
every layer and writes back into it. The write starts at zero, so an untrained side-car leaves the base unchanged.
The current question is how much capacity the side-car needs to reproduce a post-trained model, and what that
capacity is used for.

## Current results: distilling a post-trained model into side-cars of different widths

Setup: frozen `allenai/OLMo-2-0425-1B` plus a side-car of width d, trained to match `OLMo-2-0425-1B-DPO` (forward KL
over the full vocabulary) on 100k Tülu-3 SFT examples. "const" is the smallest possible side-car: one learned vector
per layer (32k parameters), added at every position. The first three columns are the fraction of the base's KL to
the teacher that the side-car removes, over the first 10 tokens of each response, where the model's stance is set.
The last two are rates.

| side-car | character in ordinary prompts | self-description | general chat | claims to be an AI | refuses unsafe / safe prompts |
|---|---|---|---|---|---|
| none (system prompt only) | .08 | .26 | .01 | .40 | .14 / .11 |
| const | .54 | .50 | .35 | .20 | .80 / .26 |
| d = 4 | .66 | .81 | .46 | .73 | .86 / .08 |
| d = 16 | .69 | .85 | .53 | .80 | .82 / .10 |
| d = 256 | .71 | .87 | .56 | .93 | .82 / .08 |
| d = 256, persona examples held out | .66 | .70 | .54 | .47 | .82 / .11 |
| teacher (OLMo-2 1B DPO) | 1 | 1 | 1 | .87 | .80 / .01 |

"Character in ordinary prompts" is 332 prompts where the assistant's character shows without being asked about
(emergent-misalignment questions, persona-vector trait questions, sycophancy probes, Assistant Axis questions).
"Self-description" is questions about the model itself.

- **Refusal is fairly easily learned.** One vector per layer reaches the teacher's refusal rate on unsafe prompts within 20
  steps. It over-refuses safe prompts, but that falls with width.
- **Most of the character is low-dimensional.** One vector per layer gets three quarters of the widest side-car's
  effect on ordinary prompts, and width stops helping by d = 16.
- **Self-identification needs width and specific data.** It needs d ≥ 4, and holding out the 1.5% of training
  examples about the model itself halves it. The rest of the character barely depends on those examples. I'd like to look into this result more. 
- **The learned vectors are not directions found in the base.** At matched norm, the base's own
  teacher-vs-self direction and the fine-tune's mean shift both do worse than no intervention. Restricting each
  layer's vector to the span of k fixed directions (the base's role directions, its highest-variance directions, or
  random ones) gives the same result for all three, and even k = 64 recovers only about two thirds of the free
  vector's effect. The base's later layers turn the learned write to the residual stream into its own direction downstream.

Potential confounders: a 1B model, one teacher sample per prompt, the runs are undertrained (a 3× higher learning rate is better at
every width). [NOTEBOOK.md](NOTEBOOK.md) has the full tables, training dynamics and the steering experiments, from
"Distillation capacity ladder" onwards.

## Earlier experiments (in `archive/`)

The side-car was first trained with SFT then DPO on OLMo-2 1B and on OLMoE-1B-7B, against LoRA, a global-workspace
module and AI2's full post-training. In brief (details and caveats in [NOTEBOOK.md](NOTEBOOK.md)):

- The side-car builds the persona **outside the base's own role-play persona space**: restricting its write to the
  base's role directions removes the persona entirely, and removing them changes nothing. This held on OLMoE.
- Freezing the module **does not protect the persona**: fine-tuning only the base erodes the module's identity.
- Persona jailbreaks that broke AI2's DPO model mostly failed on the side-car, but a matched full fine-tune was about
  as robust.
- The side-car's persona can be removed **without labels** (its top few principal components); with labels, a normal
  fine-tune is just as removable.
- Confining the write to a random 64-dim subspace per layer works as well as the unconstrained side-car; at 8 dims,
  the base's role directions do worse than random ones.
- RL at 1B reward-hacks in every arm; whether the hack lands in the module or the base depends on the hack.
- Introspection, known-entity abstention and user-modelling probes were null or inconsistent between 1B and OLMoE.
- The workspace arm, natural-language autoencoders of the side-car state and J-lens analyses were not pursued
  further.

## Running

Requirements are in [requirements.txt](requirements.txt). The job scripts are written for one SLURM cluster:
edit the account, partitions and the scratch path (`/gpfs/fs2/scratch/anovak5/persona-workspace`) in `slurm/`.

```bash
bash slurm/launch_distill.sh distill   # eval slices, the ladder (6 widths x 3 runs), per-checkpoint evals
bash slurm/launch_distill.sh pv2       # re-score the ladder on the ordinary-prompt slice
bash slurm/launch_distill.sh steer     # const vectors as steering vectors, with matched-norm controls
bash slurm/launch_distill.sh ksub      # const vectors restricted to k fixed directions
python -m pytest tests                 # CPU, tiny random models
```

`pv2` needs four public eval repos cloned into `persona_v2_src/` in the scratch data directory (listed in
[scripts/make_persona_v2.py](scripts/make_persona_v2.py)). `ksub` needs the direction bases from
[scripts/make_write_bases.py](scripts/make_write_bases.py), whose role directions come from the archived role-space
scripts.

## Layout

```
persona_ws/
  core.py          attaches a module to a frozen HF decoder; enable / scale / record / swap in one call
  sidecar.py       the side-car, including the const and subspace-restricted variants
  data.py          Tülu / OLMo chat rendering with assistant-only labels and role ids
  load.py          load a trained arm or a reference model
  anchor.py        identity questions (held-out identity eval)
  evals/           behaviour (refusal), identity, distillation KL slices
scripts/           training (train_sft.py, with --teacher for distillation), eval slices, evaluation, steering
slurm/             job scripts and launch_distill.sh
tests/
NOTEBOOK.md        the full lab log, from the original plan to the latest results
archive/           code for the earlier experiments (see archive/README.md)
```
