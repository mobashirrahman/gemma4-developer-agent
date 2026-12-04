# Deep analysis: the highest-scored public notebooks (14 November 2026)

Scope: the live 5,703-team leaderboard, the 58-task public split, and every public
notebook we could pull (244 unique kernels across three Kaggle API sort orders).
The goal is to separate a real agent improvement from a lucky draw, and to say
what we should copy, test or reject.

One task is `1/58 = 0.017`. The measured run-to-run standard deviation is about
**1.5 tasks**. A 0.20, 0.22 and 0.24 notebook are therefore one to two tasks
apart, not three different capability tiers.

The single 0.29 team (`Yurnero`) has **no public notebook**. Their forum comments
hint at a LoRA and at stability being part of the challenge, but there is no
reproducible artifact. This analysis therefore starts at the 0.24 public title;
the 0.29 row cannot be reverse-engineered from public code.

## 1. How to read a public notebook score

There are four different things people call "the score":

1. **The leaderboard row** — the best public draw of a submission.
2. **The notebook page badge** — often the author's best version, not the code
   currently in the notebook.
3. **An author-reported claim** — sometimes with an exact preserved archive,
   sometimes not.
4. **A local task-panel result** — can be 5/13 or 8/12 and still not predict the
   hidden 58-task score.

The credibility ladder used below:

| Grade | Meaning |
|---|---|
| **A** | Exact archive and an independently observed score, or a reproduced scorecard with hashes |
| **B** | Exact archive and author-reported score; file hashes match |
| **C** | Title/badge claim with partial evidence; no exact archive or no independent repeat |
| **D** | Unverified, local-only, or a change whose mechanism is not established |
| **E** | Repack or analysis, not an original scored agent |

The public record contains **one exact 0.22 archive with matched file hashes**
(Patchsmith/`denpugovkin`), **one exact 0.18 package with an independent account
score** (Flexonafft/`dennis6886`), and **one exact 0.18 scorecard** of the Hanh
V3 archive (`kashyapsinhgohil`). Everything above that is a claim, a best draw,
or a measurement.

### Top 10 by claimed score

| Rank | Notebook | Claim | Credibility |
|---:|---|---:|---|
| 1 | `honghanhhh/gemma-4-baseline-lb-0-24` | 0.24 | C — best draw; V3 0.18; reruns 0.17/0.15/no score |
| 2 | `denpugovkin/gemma-4-repair-lab-compare-before-you-submit` | 0.22 | **B** — exact archive, hashes matched |
| 3 | `hanifnoerrofiq/patchsmith-gemma-4-developer-agent` | 0.22 source | **B** — same runtime |
| 4 | `bliverrigpdoge/lb-0-22-4-config-files-no-training` | 0.22 | C — 4-file baseline; no novel mechanism |
| 5 | `davis0178/gemma-4-agent-baseline` | 0.22 | B/C — author-reported; our rerun 0.17 |
| 6 | `evgendvorkin/can-gemma-4-become-a-software-engineer` | 0.22 | B/C — exact Mikkel reproduction |
| 7 | `kevlarzanderchi/0-22-mega-ensembl` | 0.22 | D — base + unverified skills |
| 8 | `flexonafft/gemma-4-budget-aware-coding-agent-v2` | 0.22 page / 0.18 author | D — v2 unscored |
| 9 | `navyadevadiga/gemma4-swe-agent-t8-static` | 0.20 then 0.15 | B — two draws of the same archive |
| 10 | `averywright/gemma-4-caveman-thinking-0-20` | 0.20 | C — prompt style only |

`basselashraf/gemma-4-developer-agent` is a close 11th at a local 0.20 champion;
it is included below because its gate is a useful methodological control.

### Top 10 by evidence, not title

1. `denpugovkin`/Patchsmith — exact 0.22 archive, file hashes matched.
2. `dennis6886` — exact Flexonafft package scored 0.18 on an independent account.
3. `kashyapsinhgohil` — byte-identical Hanh V3 archive; page badge 0.18.
4. `alexust` — same Hanh bytes: 0.24, 0.17 and no score; timing model.
5. `navyadevadiga` — same T8 archive: 0.20 and 0.15.
6. `evgendvorkin` — exact Mikkel reproduction at 0.22; Anchor 0.18/0.12.
7. `davis0178` — author 0.22; our exact rerun 0.17.
8. `matterhorn3838` — the 9-tool ancestor, 0.18/0.17.
9. `honghanhhh` — the 0.24 title, but V3 0.18 and mixed reruns.
10. `bliverrigpdoge`/Mikkel — a 0.22 title with the plain baseline prompt.

## 2. Master ledger

| # | Notebook / artifact | Claim | Evidence grade | What it actually supports |
|---|---|---|---:|---|
| 1 | `honghanhhh/gemma-4-baseline-lb-0-24` | 0.24 | C | Best public title; V3 badge 0.18; exact reruns 0.17 and 0.15, one timeout |
| 2 | `denpugovkin/gemma-4-repair-lab-compare-before-you-submit` | 0.22 | **B** | Exact exp021 archive; file hashes matched; Patchsmith 6-tool runtime |
| 3 | `hanifnoerrofiq/patchsmith-gemma-4-developer-agent` | 0.22 source | **B** | The runtime behind exp021; 6 tools, 60 s, 28/8 |
| 4 | `bliverrigpdoge/lb-0-22-4-config-files-no-training` | 0.22 | C | 4-file baseline prompt; no novel mechanism |
| 5 | `davis0178/gemma-4-agent-baseline` | 0.22 | B/C | Author-reported 0.22; our exact rerun 0.17; 6 tools, 300 s |
| 6 | `evgendvorkin/can-gemma-4-become-a-software-engineer` | 0.22 | B/C | Reproduction of Mikkel's 4-file bundle; earlier Anchor 0.18/0.12 |
| 7 | `kevlarzanderchi/0-22-mega-ensembl` | 0.22 | D | 0.22 base + `locate.py`/`check.py` skills; unverified, skill execution risk |
| 8 | `flexonafft/gemma-4-budget-aware-coding-agent-v2` | 0.22 page / 0.18 author | D | Notebook says the v2 candidate is **unscored**; author's SuperAgent scored 0.18 |
| 9 | `navyadevadiga/gemma4-swe-agent-t8-static` | 0.20 then 0.15 | B | Same archive, two draws; 3 tools, shell edits, thinking 256 |
| 10 | `averywright/gemma-4-caveman-thinking-0-20` | 0.20 | C | Baseline prompt + "caveman" style; no new mechanism |
| 11 | `basselashraf/gemma-4-developer-agent` | 0.20 champion | D | 13-task local gate; champion 5/13; no candidate +3; 30-call variant |
| 12 | `xiuchisun/gemma-4-agent-budget-fit-31b-mainline` | none | E | Repack of the 4,677-char Budget-Fit prompt |
| 13 | `matterhorn3838/gemma-4-superagent` | 0.18/0.17 | B/C | The 9-tool prompt family that many later notebooks modify |
| 14 | `dennis6886/gemma-4-agent-0-18-exact-budget-aware-package` | 0.18 | **A** | Exact Flexonafft archive scored 0.18 on an independent account |
| 15 | `prvsiyan/gemma-and-the-shape-of-doubt` | 0.18 | B | Best 0.18; later 0.12; detailed bundle analysis |
| 16 | `kashyapsinhgohil/contract-first-gemma-4-scorecard` | 0.18 | **A** | Byte-identical Hanh V3 archive; page badge 0.18 |
| 17 | `alexust/one-bundle-three-outcomes-0-24-0-17-no-score` | 0.24/0.17/none | **A** (measurement) | Same bytes, three outcomes; 7-min cap is cheap insurance |

## 3. Configuration comparison

| Notebook | Tools | Calls | Minutes | Command timeout | Output | Thinking | Temp | Prompt chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hanh 0.24 | 9 | 28 | 8 | 240 | 8,192 | 4,096 | 0.2 | 6,985 |
| Patchsmith / Denpugovkin 0.22 | **6** | 28 | 8 | **60** | 8,192 | 4,096 | 0.2 | 4,890 |
| Mikkel 0.22 | 9 | 28 | 8 | 240 | 8,192 | 4,096 | 0.2 | 4,683 |
| Davis 0.22 | **6** | 28 | 8 | **300** | 8,192 | 4,096 | 0.2 | 3,993 |
| Evgendvorkin 0.22 | 9 | 28 | 8 | 240 | 8,192 | 4,096 | 0.2 | 4,677 |
| Kevlar 0.22 | 9 + skill | 28 | 8 | 240 | 8,192 | 4,096 | 0.2 | 5,214 |
| Flexonafft v2 | 9 | 28 | 8 | 240 | 8,192 | 4,096 | 0.2 | 6,323 |
| T8 0.20/0.15 | **3** | 25 | 8 | 240 | 8,192 | **256** | 0.3 | 7,263 |
| Caveman 0.20 | 9 | 28 | 8 | 240 | 8,192 | 4,096 | 0.2 | 5,270 |
| Basselashraf 0.20 | 9 | 30 | 8 | 240 | 8,192 | 4,096 | 0.2 | 4,246 |
| Superagent 0.18 | 9 | 28 | 8 | 240 | 8,192 | 4,096 | 0.2 | 4,913 |
| Dennis 0.18 | 9 | 28 | 8 | 240 | 8,192 | 4,096 | 0.2 | 4,677 |
| Prvsiyan 0.18 | 9 | 28 | 8 | 240 | 8,192 | 4,096 | 0.2 | 4,677 |
| Hanh V3 scorecard 0.18 | 9 | 28 | 8 | 240 | 8,192 | 4,096 | 0.2 | 6,985 |

The common recipe is unmistakable: **one agent, 28 calls, 8 minutes, 8,192
output, 4,096 thinking, temperature 0.2, 80 turns**. The interesting differences
are the **tool count**, the **command timeout**, the **prompt content**, and
whether the author added a skill, an adapter, or a local gate.

## 4. Deep profiles

### 4.1 `honghanhhh/gemma-4-baseline-lb-0-24` — the 0.24 title

**Claim:** 0.24 public. **Actual evidence:** the notebook is "v6 (0.22 config,
prompt-only edits)" on Flexonafft v2. Its V3 archive has a public page badge of
0.18 (`kashyapsinhgohil` reproduces it). Independent reruns of the exact 0.24
bundle scored 0.17 and 0.15; one rerun produced no score because the 8-minute
cap hit the 12-hour total (`alexust`).

**Configuration:** 9 tools, 28 calls, 8 minutes, 240 s command timeout, 8,192
output, 4,096 thinking, temperature 0.2, prompt 6,985 characters.

**Mechanism:** a contract-first prompt: extract exact names/messages/types,
edit by call 12, apply a parallel-implementation rule, run one focused check,
finish with `git status --short && git diff`, submit even if the local check is
red. It removes the earlier `/tmp/repro.py` step and tells the model not to use
graph tools.

**Strengths:** the prompt is coherent, self-contained, and directly addresses
the most common failure modes (no edit, wrong file, incomplete feature).

**Weaknesses:** the 0.24 title is a best draw, not a reproducible result. The
8-minute cap sits at the 12-hour edge; the 9-tool schema includes graph tools
that the prompt tells the model to ignore.

**Takeaway:** copy the contract-first + parallel-impl + git-status rules; do not
copy the 0.24 title or assume the 8-minute cap is safe.

### 4.2 `denpugovkin/gemma-4-repair-lab-compare-before-you-submit` — exact 0.22

**Claim:** exp021 public 0.22, with the exact scored ZIP preserved. **Evidence:**
we matched all six published file hashes and rebuilt the archive. This is the
strongest public artifact we found.

**Configuration:** 6 tools (`run_command`, `read_file`, `edit_file`,
`write_file`, `get_status`, `submit_patch`), 28 calls, 8 minutes, **60-second
command timeout**, 8,192 output, 4,096 thinking, 80 turns, prompt 4,890.

**Mechanism:** Patchsmith. Extract the behavior contract; read 80–120 lines;
make a supported implementation edit within **6–8 paid calls**; keep at least
**4 calls and 75 seconds** for finishing; compile after the last edit; run one
focused check; submit even if the check is red. It never uses `write_file` on
`/tmp`; scratch probes go through `run_command`.

**Strengths:** the 6-tool surface is lean; the 60-second timeout prevents one
hung command from consuming the task; the finishing reserve is explicit; the
prompt is shorter than Hanh's and has no graph-tool distraction.

**Weaknesses:** 60 seconds can be too short for slow test collection; the score
is author-reported, not independently rerun; the 8-minute cap still has the
12-hour tail risk.

**Takeaway:** this is the runtime we should treat as the incumbent for a safe
submission. We submitted it as 58343398.

### 4.3 `hanifnoerrofiq/patchsmith-gemma-4-developer-agent` — the 0.22 source

The packaging notebook for the runtime above: 6 tools, 28/8/80, 60 s, 8,192
output, 4,096 thinking, prompt 4,890. It does not claim a score itself; it is
the source credited by Denpugovkin's exp021. The value is the exact file set and
the packaging discipline, not a new model or a new prompt family.

**Takeaway:** use it as the canonical six-tool reference and keep its credits.

### 4.4 `bliverrigpdoge/lb-0-22-4-config-files-no-training` — the 0.22 baseline

**Claim:** 0.22. **Evidence:** a four-file bundle, no training, no adapter; the
prompt is the 4,683-character Budget-Fit/SuperAgent baseline. This is the bundle
Evgendvorkin reproduces.

**Configuration:** 9 tools, 28/8/240, 8,192 output, 4,096 thinking, temp 0.2.

**Mechanism:** the plain contract-first baseline: locate, read, edit by call 12,
one focused test, submit. No graph, no skills, no multi-agent.

**Strengths:** minimal moving parts; easy to audit; no adapter serving risk.

**Weaknesses:** the prompt is the same family that also scored 0.18/0.20; the
0.22 is a draw, not a mechanism.

**Takeaway:** the 0.22 label does not imply a better agent than the 0.20 label.

### 4.5 `davis0178/gemma-4-agent-baseline` — six tools, 300 seconds

**Claim:** 0.22 author-reported. **Evidence:** the exact prompt is preserved;
our exact rerun scored 0.17. The `shimauchu` temp-0.4 fork is an epsilon probe.

**Configuration:** 6 tools, 28 calls, 8 minutes, **300-second command timeout**,
8,192 output, 4,096 thinking, prompt 3,993.

**Mechanism:** contract-first, 120-line reads, edit by call 12, one focused
check, explicit `Done.` termination. It says the hidden grader never sees the
reasoning; an empty diff is zero.

**Strengths:** shortest prompt of the high-score group; six-tool surface; clear
termination; no graph.

**Weaknesses:** 300 s per command is long enough to eat the 8-minute task; the
0.22 did not reproduce for us.

**Takeaway:** the 6-tool + 300 s combination is not the differentiator; the
contract/early edit is.

### 4.6 `evgendvorkin/can-gemma-4-become-a-software-engineer` — the reproduction

**Claim:** 0.22 by reproducing Mikkel's 4-file bundle. **Evidence:** exact
Mikkel files; earlier "Anchor" instruction scored 0.18, and an extra instruction
scored 0.12, so the notebook deliberately ships the unmodified reproduction.

**Configuration:** 9 tools, 28/8/240, 8,192 output, 4,096 thinking, prompt
4,677.

**Mechanism:** no extra mechanism; the "fast coding agent" is the baseline
contract-first prompt. The author's contribution is the measurement discipline:
reproduce before adding.

**Takeaway:** a public 0.22 can be a 0.18 agent plus a good draw. Extra prompt
lines can hurt (Anchor 0.12).

### 4.7 `kevlarzanderchi/0-22-mega-ensembl` — the skill ensemble

**Claim:** 0.22 base plus a `code-tools` skill: `locate.py` (identifier/error
string ensemble localizer, 6 candidate files) and `check.py` (compile changed
files, run the closest test, print diff stat). The author explicitly asks for
reports; the score is unverified.

**Configuration:** 9 tools + skill, 28/8/240, 8,192 output, 4,096 thinking,
prompt 5,214.

**Mechanism:** one extra tool call for localization and one for post-edit
checking; the claim is that 28% of runs end with no patch and 28% edit the wrong
file, so the two scripts target those failures.

**Risk:** skill-only bundles have scored **0.00** live even when they work in
local Docker (`758547`), and a bad skill name also scores 0.00 (`758854`). The
skill execution path is not proven. The base 0.22 is doing most of the work.

**Takeaway:** do not ship a skill-dependent bundle before a live skill test. A
host-side localizer is an interesting experiment, but not a proven 0.22
mechanism.

### 4.8 `flexonafft/gemma-4-budget-aware-coding-agent-v2` — the unscored v2

**Claim:** the page is associated with 0.22; the notebook's own text says:
"Our SuperAgent adaptation scored 0.18. This candidate has not been scored. It
adds bounded independent searches, focused caller/test reads, and recovery from
exact-match editing failures."

**Configuration:** 9 tools, 28/8/240, 8,192 output, 4,096 thinking, prompt
6,323.

**Mechanism:** bounded independent searches, caller/test reads, edit-failure
recovery; no graph tools. It is the base Hanh v6 modifies.

**Version note:** an earlier review listed a 4,677-character prompt as
Flexonafft's. The downloaded v2 notebook actually contains a 6,323-character
prompt and says the v2 candidate is unscored; the 4,677-character prompt is the
Budget-Fit/Mikkel baseline. Kaggle page badges are version-dependent; always
check the notebook body.

**Takeaway:** a page badge can outrun the notebook's own claim. The v2 candidate
is an unscored hypothesis; Hanh's 0.24 title is a later draw on top of it.

### 4.9 `navyadevadiga/gemma4-swe-agent-t8-static` — three tools, thinking 256

**Claim:** 0.20 on 23 October, then 0.15 on 28 October for the identical
version. **Evidence:** the author reports both; mean ~0.175.

**Configuration:** 3 tools (`run_command`, `read_file`, `submit_patch`), no
`edit_file`; shell heredoc edits; 25 calls, 8 minutes, 240 s, 40 turns,
temperature 0.3, top_k 64, **thinking 256**, output 8,192, prompt 7,263.

**Mechanism:** minimal tool surface, shell-only edits, aggressive "caveman"
thinking brevity, early edit by call 8, one check. It avoids edit-tool failures
by editing through Python heredocs.

**Strengths:** the smallest tool schema; no graph; fast; demonstrates that a 3-
tool agent can reach 0.20.

**Weaknesses:** the same archive scored 0.15; shell edits are error-prone;
thinking 256 may lose on harder tasks; 40 turns is low.

**Takeaway:** tool minimalism is viable, but the 0.20/0.15 spread is the
clearest public demonstration that a single score is not a mechanism.

### 4.10 `averywright/gemma-4-caveman-thinking-0-20` — the style control

**Claim:** 0.20. **Configuration:** 9 tools, 28/8/240, 8,192/4,096, temp 0.2,
prompt 5,270: the baseline prompt plus a "think like a caveman" blurb.

**Mechanism:** prompt style only. It is a useful negative control: changing the
voice does not change the score.

**Takeaway:** do not spend a submission on style. The score is the same as the
baseline.

### 4.11 `basselashraf/gemma-4-developer-agent` — the local gate

**Claim:** "exact 0.20 champion", 9 tools, 30 calls, 8 minutes, 240 s, 80 turns,
8,192/4,096, temp 0.2, prompt 4,246. The notebook runs a 13-task local subset
and a gate: no candidate is promoted unless it beats the champion by +3.

**Result:** the champion scored **5/13**; no candidate reached +3; the notebook
wrote `submission_gate_failed.zip` instead of submitting. Variants included
45 calls / 15 minutes and a 6,251-char repair prompt.

**Strengths:** pre-registered gate, no accidental promotion, honest negative
result.

**Weaknesses:** 13 tasks cannot resolve a 1–2-task difference; the 0.20 champion
is the same baseline family.

**Takeaway:** copy the gate discipline; do not treat a 5/13 local run as a
leaderboard forecast.

### 4.12 `xiuchisun/gemma-4-agent-budget-fit-31b-mainline` — repack, no score

A 4-file repack of the 4,677-character Budget-Fit prompt: 9 tools, 28/8/240,
8,192/4,096. No score claim and no new mechanism. It is useful only as evidence
that the same four files circulate under many names.

### 4.13 `matterhorn3838/gemma-4-superagent` — the 0.18 ancestor

**Claim:** 0.18/0.17. **Configuration:** 9 tools, 28/8/240, 8,192/4,096,
prompt 4,913.

**Mechanism:** the original 9-tool prompt that Flexonafft, Hanh and many others
modify. It establishes the family: exact contract, read small regions, edit by
call 12, one test, submit.

**Takeaway:** most of the "new" public prompts are edits of this ancestor. The
family spans 0.15–0.24.

### 4.14 `dennis6886/gemma-4-agent-0-18-exact-budget-aware-package` — exact 0.18

**Claim:** verified account public 0.18 with the exact Flexonafft ZIP. The
notebook says the upstream page showed 0.22 while this account scored 0.18 with
the archived package.

**Takeaway:** a direct independent reproduction of the 0.22-family bundle at
0.18. This is why we do not treat any 0.22 title as a stable mean.

### 4.15 `prvsiyan/gemma-and-the-shape-of-doubt` and `kashyapsinhgohil` — 0.18 reproductions

- `prvsiyan`: best 0.18, latest 0.12; detailed bundle comparison; no causal
  score claim.
- `kashyapsinhgohil`: byte-identical Hanh V3 archive; the Kaggle page badge was
  0.18. This is the strongest evidence that the "0.24" notebook is a later,
  luckier draw of a 0.18 archive.

### 4.16 `alexust/one-bundle-three-outcomes-0-24-0-17-no-score` — the score forensics

The same Hanh bundle, byte for byte, produced **0.24**, **0.17**, and **no
score**. The 8-minute cap sits at approximately 12 hours for 120 tasks; 7 minutes
buys ~40 minutes of margin and costs at most one task in 30. This is the single
most useful public measurement for deciding the live cap.

**Takeaway:** treat 8 minutes as an outer bound, prefer 7 minutes, and never
interpret one draw as a mechanism.

## 5. Cross-cutting findings

1. **The 0.18–0.24 band is one family.** The baseline 4,677-char prompt, Mikkel's
   4,683-char repack, Evgendvorkin's 4,677, the Caveman 5,270, Flexonafft's
   6,323, Hanh's 6,985 and Patchsmith's 4,890 all score in the same band. The
   prompt length and title do not order the scores.
2. **The exact 0.22 recipe is Patchsmith.** Six tools, 60 s, 28/8, 8,192/4,096,
   contract-first, 6–8 paid calls, 4-call/75-s reserve, compile after the last
   edit, one focused check. It is the only high-score artifact with matched file
   hashes.
3. **Six vs nine tools is not the main lever.** Patchsmith and Davis use six;
   Hanh, Mikkel, Evgendvorkin and Flexonafft use nine. Both groups span 0.17–0.24.
   The graph tools are ignored or explicitly forbidden in every high-score
   prompt.
4. **The command timeout is a real design choice.** Patchsmith uses 60 s and got
   an exact 0.22; Davis uses 300 s and got 0.22 author/0.17 rerun; the 240 s
   baseline spans 0.15–0.22. A shorter timeout prevents one hung command from
   consuming the task, but can truncate slow tests. We are testing 60 s.
5. **Output, thinking and sampling are saturated.** 8,192 output and 4,096
   thinking are the common regime. T8's 256 thinking scored 0.20/0.15; 16k
   output scored 3/12 vs 4/12 for 8k in our rich panel. There is no public
   evidence that 16k or 2k thinking is a free win.
6. **Prompt content matters more than prompt length.** Hanh's 6,985 and
   Patchsmith's 4,890 both encode the same four decisions: contract, locate,
   edit early, verify once. Davis's 3,993 is the shortest and still scored 0.22
   author. The "caveman" +1.6k prompt scored 0.20.
7. **Adapters, skills and multi-agent are unproven.** Flexonafft v2 is unscored;
   Kevlar's skill ensemble is unverified and skill-only bundles score 0.00;
   Ayush's adapter notebook gives no score beyond "usual range 0.12–0.22";
   LoRA/SFT/DPO repeatedly lower solve rate or time out. The 0.29 team has no
   public code.
8. **Local gates are honest but underpowered.** Basselashraf's 13-task gate kept
   the 0.20 champion because no candidate reached +3. A 13-task panel cannot
   resolve a 1–2-task gain; the same is true of our 12-task Stage 1.
9. **Submission count is part of the method.** The 0.22+ band has a median of
   ~21 submissions; the field has ~5. The public top is a best-of-many draws,
   not a single immutable agent.
10. **The top 0.29 is not reproducible from public code.** Yurnero has no public
    notebook; the comments hint at a LoRA and stability. Do not copy a guess.

## 6. What we should adopt

- **Adopt the Patchsmith runtime**: 6 native tools, 60 s command timeout, 28
  calls / 8 minutes / 80 turns, 8,192 output, 4,096 thinking, contract-first,
  edit in 6–8 paid calls, keep 4 calls / 75 s, compile after the last edit,
  one focused check, submit even if red. This is our banker.
- **Adopt Hanh's two best rules**: apply the change to parallel implementations
  and finish with `git status --short && git diff` (untracked files count).
- **Adopt our `mirror_early` additions**: edit by call 10, producer-file rule,
  return-value check, duplicate-anchor recovery, no `/tmp` write, 60-line reads.
  Stage 1 showed unique wins on `rich_3521` and `rich_3470` across arms.
- **Adopt the 7-minute cap as the live default.** 8 minutes sits at the 12-hour
  edge; 7 minutes costs at most one task in 30 in the public timing study.
- **Adopt the two-final policy**: one 6–7-minute low-risk agent, one 7–8-minute
  high-upside arm; the better private score counts.
- **Adopt the local gate discipline**: require ≥3 tasks over baseline on a fixed
  panel before promotion; do not promote a +1 result.

## 7. What we should reject

- 16k output as a free win (3/12 vs 4/12 in our panel).
- 40 calls or 12-minute caps (timeouts; 40/6/1024 scored 0.12/0.10).
- Graph tools (ignored; async graph incomplete).
- Skill-only or skill-dependent bundles (0.00 live; 0.00 even with a good local
  Docker run).
- LoRA/SFT/DPO without a paired held-out gain (public and our own results
  negative; adapters slow decode).
- Repackaging a public 0.24 title and expecting 0.24 (exact reruns 0.15–0.17).
- Treating a 13-task or 12-task local gate as a leaderboard forecast.

## 8. What this means for our queue

The live queue reflects the evidence:

1. Banker `58343398` — exact Patchsmith 0.22 parent (pending).
2. `patchsmith022_notebook` — private notebook version of the same archive,
   output SHA `369bcce2…`; next allowed day, to sample the draw.
3. `patchsmith60_7min` — exact parent, 7-minute safety fallback, 23 November.
4. Disabled: `mirror_early_7min`, `search_agent_7min`, `patchsmith60_6min`.
5. Disabled after Stage 1: `patchsmith16k_7min`, `patchsmith16k_8min`,
   `rich_headroom16k`.

The next real experiment is Stage 2 on 23 rich tasks with baseline, `hanh024`,
`mirror_early` and `patchsmith60_8k`. Only a consistent ≥3-task gain should
replace the banker or the 7-minute fallback.

## 9. Sources

- Raw leaderboard: `research/raw/leaderboard_20261114.json`.
- Forum snapshot: `research/DISCUSSIONS.md` and
  `research/raw/discussions_20261114/`.
- Public notebooks: `research/public_notebooks/` and
  `research/public_notebooks_20261114/`; extracted configs under
  `research/public_notebooks/_extracted/`.
- Our Stage 1 results: `docs/rich_panel_results.md` and
  `outputs/opus_ws/kaggle_31b_rich_c_run/`, `..._rich_d_run/`.
- Score-noise and compaction analysis: `mobassir/why-your-leaderboard-can-t-see-a-3-point-gain`,
  `rodrigospalma/same-file-up-to-4-tasks-apart-read-the-lb`,
  `alexust/one-bundle-three-outcomes-0-24-0-17-no-score`.
- Exact scorecards: `denpugovkin/...`, `dennis6886/...`,
  `kashyapsinhgohil/contract-first-gemma-4-scorecard`.
