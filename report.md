---
title: Homework 4 Ukrainian Grade-5 Math with MamayLM-4B
author: Daryna Antoniuk
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Summary

Small models due to their nature often get the arithmetic wrong. So my model writes a short Python program, i run it and the result is the answer (Program-of-Thought, PoT). I fine-tuned MamayLM-4B with LoRA on checked solutions from Qwen3-4B, both for the train problems and for 6709 problems from my own generator. On my validation split it scores $100\%$; the best prompt without fine-tuning scores $96.89\%$.

## Method

1. Validation. I split `train.csv` into `pool` ($70\%$, 1068 problems) and `val` ($30\%$, 458 problems) within each skill, with a fixed seed. Prompting is slow, so prompts are compared on a stratified half of `val` (225 problems). Fine-tuned models are scored on all of `val` and on the same 225 problems.
2. Answer format. Kaggle compares answers as text. In `train`, an integer stays an integer, and a non-integer is a decimal if the problem has a decimal, otherwise a fraction `a/b` ("926 : 1000" $\rightarrow$ `463/500`). The model computes the exact value with `Fraction`, and my function writes it in this format. The rule reproduces all 1526 `train` answers.
3. Running the code. I run the model's Python block in a separate process (10 s limit, no file or network access) and read the variable `answer`. My code only runs the program and formats the number.
4. Teacher. Qwen3-4B-Instruct solves each `pool` problem 5 times (1 greedy, 4 samples). I keep up to 2 different solutions whose code gives the correct answer: 2023 solutions for $98.9\%$ of `pool`. Qwen3 never sees the test.
5. Synthetic data. My generator covers all 29 skills. It picks the numbers first and builds the problem from them, so the answer is always right. Problems that match `train` are dropped. It made 6709 problems (221 per skill, 321 for the three word-problem skills), and 6669 teacher solutions ($99.4\%$) passed the check.
6. Fine-tuning. LoRA SFT with Unsloth: 4-bit base, $r = 16$, $\alpha = 32$ on all language-model layers, 1 epoch, batch 16, loss only on the answer, same zero-shot PoT prompt as on the test. I trained MamayLM and Gemma on `pool` and synthetic data (8692 examples), and MamayLM on `pool` only (2023 examples) to measure the effect of the synthetic data.
7. Inference. vLLM on $2 \times$ T4. For each problem I take 1 greedy answer and 8 samples ($t = 0.7$) and pick the most freqient answer (self-consistency).

## Results

Accuracy on `val`, in $\%$. Prompting rows use 225 problems, fine-tuned rows all 458 (on the same 225 they also score $100\%$). More tables and figures are in the appendix.

| Setup | Gemma | MamayLM |
|---|---|---|
| Zero-shot CoT (like the organizers' baseline) | 80.44 | 87.11 |
| Few-shot PoT and voting (best prompting) | 96.00 | 96.89 |
| Fine-tuned, one answer | 99.56 | 99.78 |
| Fine-tuned and voting | 100.00 | 100.00 |

- PoT fixes the arithmetic. With CoT the models write things like "9,6 + 9,5" $\rightarrow$ 18.1. With few-shot PoT the remaining errors come from misreading the problem, such as LCM computed as a product or 1 t taken as 100 centners.
- Without fine-tuning the model needs examples: zero-shot PoT gets only $48\%$ (Gemma) and $61\%$ (MamayLM), because the model often writes no code I can run.
- After finetuning the model writes working code without examples, and the misreading errors are gone. The students beat the teacher ($94.76\%$) because they learned only from checked solutions.
- The synthetic data helps: without it MamayLM makes 14 errors with one answer ($96.94\%$), with it 1 error.
- Voting helps weaker models most: $+1.3$ points for base Gemma, $+2.8$ for MamayLM without synthetic data.

The two submissions differ in 4 test rows. In the two I read, Gemma takes 1 t as 100 centners and MamayLM is right. $100\%$ on 458 problems does not guarantee no errors on the 7.8 times larger test.

## What did not work

1. Gemma 3 in float16. T4 has no bfloat16, and in plain float16 Gemma 3 overflows. My first full run produced garbage ("our our our") and $0\%$ on `val`, and float32 on two GPUs failed to start, most likely because of memory. I wrote a small vLLM plugin that keeps the residual stream in float32. Its answers matched float32 on all smoke-test problems, and it is about 2.5 times faster.
2. Empty answers after fine-tuning. In early tset runs the fine-tuned models answered with nothing. Replacing Unsloth's merge with a PEFT merge did not help. The cause was in data: most synthetic solutions were stored as lists, the chat template turned them into empty answers, and the model learned to stay silent. I fixed the data and added a check that every training answer contains code.
3. Weighting synthetic data by errors. I planned more problems for skills where the base models fail. The synthetic set came from the first run, where the base models scored $0\%$ everywhere because of the float16 bug, so the split is uniform. This also means `val` played no part in making the synthetic data.
4. Prompts. Zero-shot PoT was the worst strategy, and few-shot CoT made MamayLM worse than zero-shot CoT ($83.56\%$ against $87.11\%$). An ensemble of the two fine-tuned models also scored $100\%$, but I did not submit it, because the answers must come from one model.
5. Kaggle limits. The first full run was stopped at about 12 hours. I added a time guard and resume from results saved as a Kaggle dataset; the final run reused the teacher outputs this way. Kaggle does not pass secrets to runs started from the command line, so models are downloaded anonymously (Gemma from `unsloth/gemma-3-4b-it`, the same weights as `google/gemma-3-4b-it`).

## Final model and how to run it

- Model: MamayLM-Gemma-3-4B-IT with my LoRA adapter (`mamay_full`), the PoT prompt, and voting over 1 greedy answer and 8 samples.
- Hugging Face: [darynaantoniuk/MamayLM-4B-uk-math5-pot-lora](https://huggingface.co/darynaantoniuk/MamayLM-4B-uk-math5-pot-lora)
- Selected submissions: `submission.csv` (MamayLM, `mamay_full`) and `submission_gemma_full.csv` (Gemma, `gemma_full`).
- Code: `hw4_Antoniuk.ipynb`, one notebook with all steps and outputs.

To reproduce on Kaggle:

1. Open the notebook, add the competition data, set GPU T4 x2 and Internet On. A secret `HF_TOKEN` is only needed to publish the adapter.
2. Set `SMOKE = True` and run all: a check of every step on small data in 30 to 60 minutes.
3. Set `SMOKE = False` and run all: about 9 hours (7.7 in my run, which reused the teacher outputs). The submissions, `images/` and `hf_upload/` appear in `/kaggle/working`.
4. If the time guard stops the run, save `/kaggle/working/artifacts` as a dataset named `hw4-ckpt-...`, add it as an input and run again. Finished steps are skipped.

To use only the adapter: load MamayLM with the adapter (PEFT), send the problem in the prompt from `prompt_template.txt`, run the Python block from the answer and read `answer`.

## Appendix

Table A1. Prompting on 225 `val` problems, accuracy in $\%$.

| Strategy | Gemma | MamayLM |
|---|---|---|
| `zs_direct`: answer only | 67.56 | 70.22 |
| `zs_cot`: step-by-step reasoning | 80.44 | 87.11 |
| `fs_cot`: reasoning, 3 examples | 90.67 | 83.56 |
| `zs_pot`: program, no examples | 48.00 | 60.89 |
| `fs_pot`: program, 3 examples | 94.67 | 96.44 |
| `fs_pot_sc`: `fs_pot` and voting over 9 answers | 96.00 | 96.89 |

Table A2. Fine-tuned models on all 458 `val` problems, accuracy in $\%$.

| Model | Training data | One answer | Voting |
|---|---|---|---|
| `mamay_full` (MamayLM) | `pool` and synthetic, 8692 | 99.78 | 100.00 |
| `gemma_full` (Gemma) | `pool` and synthetic, 8692 | 99.56 | 100.00 |
| `mamay_pool` (MamayLM) | `pool` only, 2023 | 96.94 | 99.78 |

![Accuracy per skill for the prompting strategies](images/val_per_skill_prompting.png)

![Accuracy per skill: best prompting against the fine-tuned models](images/val_per_skill_ft.png)

![Accuracy against the number of voting samples](images/sc_curve_ft.png)

![Training loss](images/sft_loss.png)
