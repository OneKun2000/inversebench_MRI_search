"""
Search agents for the InverseBench-MRI algorithm-search task.

Self-contained adaptation of CO-Bench's FunSearch (island model) wired to
DeepSeek via LiteLLM.  GreedyRefine is kept as a robust fallback.

Only stdlib + numpy are used by the island model; the LLM call goes through
litellm.completion so any provider string works (we use deepseek/...).
"""
import os
import re
import time
import random
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import numpy as np


# --------------------------------------------------------------------------- #
#  LLM call (DeepSeek via LiteLLM)
# --------------------------------------------------------------------------- #
def call_llm(question: str, model: str = "deepseek/deepseek-v4-flash",
             reasoning_effort: Optional[str] = None, api_key: Optional[str] = None,
             max_retries: int = 4) -> str:
    import litellm
    from litellm import completion
    litellm.drop_params = True          # silently drop unsupported params (e.g. reasoning_effort)
    if api_key is None:
        api_key = os.environ.get("DEEPSEEK_API_KEY")
    messages = [{"role": "user", "content": question}]
    last_err = None
    for attempt in range(max_retries):
        try:
            response = completion(model=model, messages=messages,
                                  reasoning_effort=reasoning_effort, api_key=api_key,
                                  timeout=300)
            return response.choices[0].message.content
        except Exception as e:                       # network / rate-limit hiccups
            last_err = e
            time.sleep(min(30, 5 * (attempt + 1)))
    raise RuntimeError(f"LLM call failed after {max_retries} retries: {last_err}")


def extract_code_blocks(response: str):
    pattern_backticks = r"```python\s*(.*?)\s*```"
    pattern_dashes = r"^-{3,}\s*\n(.*?)\n-{3,}"
    blocks = re.findall(pattern_backticks, response, re.DOTALL)
    blocks.extend(re.findall(pattern_dashes, response, re.DOTALL | re.MULTILINE))
    return blocks


# --------------------------------------------------------------------------- #
#  FunSearch island model (adapted from CO-Bench agents/funsearch_agent/model.py)
# --------------------------------------------------------------------------- #
class _Sol:
    def __init__(self, code, prompt_id=None, version=None):
        self.code = code
        self.prompt_id = prompt_id
        self.version = version
        self.score = None
        self.score_detail = None

    def __len__(self):
        return len(self.code)


def _softmax(x, temperature=1.0):
    e_x = np.exp((x - np.max(x)) / temperature)
    return e_x / e_x.sum()


class _Cluster:
    def __init__(self, score, solution):
        self.score = score
        self.solutions = [solution]

    def add_solution(self, solution):
        self.solutions.append(solution)

    def sample_solution(self):
        if len(self.solutions) == 1:
            return self.solutions[0]
        lengths = [len(s) for s in self.solutions]
        min_len, max_len = min(lengths), max(lengths)
        if min_len == max_len:
            return random.choice(self.solutions)
        normalized = [(l - min_len) / (max_len - min_len + 1e-6) for l in lengths]
        probs = _softmax(-np.array(normalized))
        return self.solutions[np.random.choice(len(self.solutions), p=probs)]


class _Island:
    def __init__(self, solution_template, functions_per_prompt=2):
        self.solution_template = solution_template
        self.functions_per_prompt = functions_per_prompt
        self.clusters = {}
        self.best_score = float("-inf")
        self.best_solution = None
        self.next_version = 0

    def register_solution(self, solution, score):
        solution.score = score
        if score > self.best_score:
            self.best_score = score
            self.best_solution = solution
        if score not in self.clusters:
            self.clusters[score] = _Cluster(score, solution)
        else:
            self.clusters[score].add_solution(solution)

    def get_prompt(self):
        if not self.clusters:
            return self.solution_template, self.next_version
        scores = sorted(self.clusters.keys(), reverse=True)
        num = min(self.functions_per_prompt, len(scores))
        chosen = [self.clusters[s].sample_solution() for s in scores[:num]]
        prompt = self._generate_prompt(chosen)
        version = self.next_version
        self.next_version += 1
        return prompt, version

    def _generate_prompt(self, solutions):
        prompt = self.solution_template + "\n\n"
        prompt += ("# The following are one or more previously evaluated solutions. Each score is "
                   "the mean dynamic-range PSNR (in dB) over the validation slices, where higher "
                   "is better; for reference, a strong classical baseline attains approximately "
                   "29 to 30 dB.\n\n")
        for i, sol in enumerate(solutions):
            prompt += f"# Solution {i + 1} (score: {sol.score}):\n"
            prompt += "```python\n" + sol.code + "\n```\n\n"
            if sol.score_detail:
                prompt += "# Per-slice detail: " + sol.score_detail + "\n\n"
        prompt += ("# Propose an improved solution that addresses the limitations of the attempts "
                   "above. First state a concise plan in natural language, then provide the "
                   "implementation. The new solution should be substantively different from, and "
                   "more effective than, the preceding ones. Enclose the code in a single "
                   "```python ... ``` block with the entry point named `def solve(**kwargs)`, and "
                   "avoid dashed separator lines. The per-slice time budget should be respected.")
        return prompt


class _FunsearchCore:
    def __init__(self, full_template, num_islands=10, functions_per_prompt=2,
                 reset_period=4 * 60 * 60):
        self.num_islands = num_islands
        self.islands = [_Island(full_template, functions_per_prompt) for _ in range(num_islands)]
        self.prompts = {}
        self.next_prompt_id = 0
        self.reset_period = reset_period
        self.last_reset_time = time.time()
        self.best_scores = [float("-inf")] * num_islands
        self.best_solutions = [None] * num_islands

    def get_prompt(self):
        island_id = random.randint(0, self.num_islands - 1)
        prompt, version = self.islands[island_id].get_prompt()
        prompt_id = self.next_prompt_id
        self.prompts[prompt_id] = (island_id, version, None)
        self.next_prompt_id += 1
        return prompt, prompt_id

    def pull_score(self, prompt_id, score, score_detail, solution_code):
        island_id, version, _ = self.prompts[prompt_id]
        sol = _Sol(solution_code, prompt_id, version)
        sol.score = score
        sol.score_detail = score_detail
        self.prompts[prompt_id] = (island_id, version, sol)
        self.islands[island_id].register_solution(sol, score)
        if score > self.best_scores[island_id]:
            self.best_scores[island_id] = score
            self.best_solutions[island_id] = sol
        if time.time() - self.last_reset_time > self.reset_period:
            self.reset_islands()
            self.last_reset_time = time.time()

    def reset_islands(self):
        indices = np.argsort(self.best_scores)
        num_to_reset = self.num_islands // 2
        for i in range(num_to_reset):
            island_id = indices[i]
            donor_id = indices[-(i % (self.num_islands - num_to_reset) + 1)]
            self.islands[island_id] = _Island(self.islands[island_id].solution_template,
                                              self.islands[island_id].functions_per_prompt)
            if self.best_solutions[donor_id] is not None:
                d = self.best_solutions[donor_id]
                self.islands[island_id].register_solution(d, d.score)
            self.best_scores[island_id] = self.islands[island_id].best_score
            self.best_solutions[island_id] = self.islands[island_id].best_solution


# --------------------------------------------------------------------------- #
#  Public agents
# --------------------------------------------------------------------------- #
@dataclass
class _Record:
    code: str
    prompt_id: Optional[int] = None
    score: Optional[float] = None
    feedback: Optional[str] = None
    response: Optional[str] = None


def _build_template(problem_description, timeout):
    return (
        f"You are an expert in computational imaging and inverse problems, addressing the "
        f"following reconstruction task.\n\n"
        f"# Problem description\n{problem_description}\n\n"
        f"Design the most effective algorithm you can. Any available Python package (for example "
        f"torch or numpy) may be used. Provide the complete implementation within a single "
        f"```python ... ``` code block, with the entry point named `def solve(**kwargs)`. A "
        f"per-slice time budget of {timeout:.0f} seconds applies, and the implementation should "
        f"return the best attainable reconstruction within this budget."
    )


class FunSearch:
    def __init__(self, problem_description, timeout=60, model="deepseek/deepseek-v4-flash",
                 reasoning_effort=None, api_key=None, num_islands=10, functions_per_prompt=2,
                 reset_period=4 * 60 * 60):
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.api_key = api_key
        self.records = []
        template = _build_template(problem_description, timeout)
        self.core = _FunsearchCore(template, num_islands=num_islands,
                                   functions_per_prompt=functions_per_prompt,
                                   reset_period=reset_period)

    def step(self):
        prompt, prompt_id = self.core.get_prompt()
        response = call_llm(prompt, model=self.model, reasoning_effort=self.reasoning_effort,
                            api_key=self.api_key)
        blocks = extract_code_blocks(response)
        if not blocks:
            # no parseable code; record an empty candidate so the loop keeps going
            self.records.append(_Record(code="", prompt_id=prompt_id, response=response))
            return ""
        code = textwrap.dedent(blocks[0])
        self.records.append(_Record(code=code, prompt_id=prompt_id, response=response))
        return code

    def feedback(self, score, feedback):
        self.records[-1].score = score
        self.records[-1].feedback = feedback
        self.core.pull_score(self.records[-1].prompt_id, score, feedback, self.records[-1].code)

    def finalize(self):
        scored = [r for r in self.records if r.score is not None]
        return sorted(scored, key=lambda x: x.score)[-1].code if scored else ""


class GreedyRefine:
    def __init__(self, problem_description, timeout=60, model="deepseek/deepseek-v4-flash",
                 reasoning_effort=None, api_key=None):
        self.problem_description = problem_description
        self.timeout = timeout
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.api_key = api_key
        self.records = []

    def step(self):
        if not self.records:
            prompt = _build_template(self.problem_description, self.timeout)
        else:
            best = sorted([r for r in self.records if r.score is not None],
                          key=lambda x: x.score)[-1]
            prompt = (
                f"You are an expert in computational imaging and inverse problems, addressing the "
                f"following reconstruction task.\n\n{self.problem_description}\n\n"
                f"A previously developed solution is shown below; its score is the mean "
                f"dynamic-range PSNR (in dB), where higher is better.\n\n"
                f"```python\n{best.code}\n```\n\n"
                f"Evaluation detail:\n{best.feedback}\n\n"
                f"First state a concise plan for improving it, then provide the implementation. If "
                f"a fundamentally different approach is clearly superior, it should be adopted. "
                f"Enclose the code in a single ```python ... ``` block with the entry point named "
                f"`def solve(**kwargs)`. A per-slice time budget of {self.timeout:.0f} seconds applies."
            )
        response = call_llm(prompt, model=self.model, reasoning_effort=self.reasoning_effort,
                            api_key=self.api_key)
        blocks = extract_code_blocks(response)
        code = textwrap.dedent(blocks[0]) if blocks else ""
        self.records.append(_Record(code=code, response=response))
        return code

    def feedback(self, score, feedback):
        self.records[-1].score = score
        self.records[-1].feedback = feedback

    def finalize(self):
        scored = [r for r in self.records if r.score is not None]
        return sorted(scored, key=lambda x: x.score)[-1].code if scored else ""


class BestOfN:
    """Draw N independent candidates from the same prompt and keep the best-scoring one.

    Unlike FunSearch and GreedyRefine, prior feedback does not influence later samples;
    diversity comes from the sampling temperature alone.
    """

    def __init__(self, problem_description, timeout=60, model="deepseek/deepseek-v4-flash",
                 reasoning_effort=None, api_key=None):
        self.problem_description = problem_description
        self.timeout = timeout
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.api_key = api_key
        self.records = []

    def step(self):
        prompt = _build_template(self.problem_description, self.timeout)
        response = call_llm(prompt, model=self.model, reasoning_effort=self.reasoning_effort,
                            api_key=self.api_key)
        blocks = extract_code_blocks(response)
        code = textwrap.dedent(blocks[0]) if blocks else ""
        self.records.append(_Record(code=code, response=response))
        return code

    def feedback(self, score, feedback):
        self.records[-1].score = score
        self.records[-1].feedback = feedback

    def finalize(self):
        scored = [r for r in self.records if r.score is not None]
        return sorted(scored, key=lambda x: x.score)[-1].code if scored else ""
