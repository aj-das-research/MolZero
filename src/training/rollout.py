"""vLLM-based rollout manager for batched molecular generation.

Handles batched inference using vLLM's offline LLM engine, with
configurable sampling parameters. Extracts SMILES strings from
``<answer>...</answer>`` tags in model outputs.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from src.molecules.smiles_utils import extract_smiles_from_answer

logger = logging.getLogger(__name__)

# Pattern for splitting chain-of-thought from final answer.
_COT_ANSWER_SPLIT = re.compile(
    r"(.*?)<answer>\s*(.*?)\s*</answer>",
    re.DOTALL | re.IGNORECASE,
)


@dataclass
class RolloutConfig:
    """Configuration for the vLLM rollout manager.

    Attributes:
        model_name_or_path: HuggingFace model identifier or local path.
        temperature: Sampling temperature. Higher values produce more
            diverse outputs.
        top_p: Nucleus sampling probability threshold.
        max_tokens: Maximum number of tokens to generate per sample.
        group_size: Number of candidate molecules to generate per prompt (n).
        stop_sequences: Sequences that terminate generation.
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        gpu_memory_utilization: Fraction of GPU memory to use.
        seed: Random seed for reproducibility. ``None`` for non-deterministic.
    """

    model_name_or_path: str = "meta-llama/Llama-3.1-8B-Instruct"
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 2048
    group_size: int = 8
    stop_sequences: list[str] = field(default_factory=lambda: ["</answer>"])
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    seed: int | None = None


class VLLMRolloutManager:
    """Manages batched generation of molecular candidates using vLLM.

    The rollout manager wraps vLLM's offline ``LLM`` engine to generate
    multiple candidate molecules per prompt. Each prompt typically
    contains a molecular optimization task, and the model produces
    chain-of-thought reasoning followed by a SMILES string enclosed in
    ``<answer>...</answer>`` tags.

    Args:
        config: Rollout configuration. If ``None``, defaults are used.
    """

    def __init__(self, config: RolloutConfig | None = None) -> None:
        self.config = config or RolloutConfig()
        self._llm = None
        self._sampling_params = None

    def _ensure_engine(self) -> None:
        """Lazily initialize the vLLM engine on first use."""
        if self._llm is not None:
            return

        try:
            from vllm import LLM, SamplingParams
        except ImportError:
            raise ImportError(
                "vLLM is required for VLLMRolloutManager. "
                "Install it with: pip install vllm"
            )

        logger.info(
            "Initializing vLLM engine with model=%s, tp=%d",
            self.config.model_name_or_path,
            self.config.tensor_parallel_size,
        )

        self._llm = LLM(
            model=self.config.model_name_or_path,
            tensor_parallel_size=self.config.tensor_parallel_size,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            seed=self.config.seed,
            trust_remote_code=True,
        )

        self._sampling_params = SamplingParams(
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            max_tokens=self.config.max_tokens,
            n=self.config.group_size,
            stop=self.config.stop_sequences,
        )

    def generate(
        self,
        prompts: list[str],
    ) -> list[list[tuple[str, str]]]:
        """Generate candidate molecules for a batch of prompts.

        For each prompt, generates ``group_size`` candidate responses
        and extracts SMILES strings from ``<answer>...</answer>`` tags.

        Args:
            prompts: List of B formatted prompts, each describing a
                molecular optimization task.

        Returns:
            A list of B lists, each containing G ``(smiles, cot_trace)``
            tuples. The *smiles* string is the extracted SMILES (empty
            string if extraction failed). The *cot_trace* is the full
            generated text including chain-of-thought reasoning.
        """
        self._ensure_engine()

        outputs = self._llm.generate(prompts, self._sampling_params)

        results: list[list[tuple[str, str]]] = []
        for request_output in outputs:
            group: list[tuple[str, str]] = []
            for completion in request_output.outputs:
                raw_text = completion.text
                # Re-append the stop sequence since vLLM strips it.
                full_text = raw_text + "</answer>"
                smiles = extract_smiles_from_answer(full_text)
                cot_trace = full_text
                group.append((smiles, cot_trace))
            results.append(group)

        return results

    def generate_with_logprobs(
        self,
        prompts: list[str],
    ) -> list[list[dict]]:
        """Generate candidates and return log-probabilities.

        Similar to :meth:`generate`, but additionally returns
        per-token and per-sequence log-probabilities needed for
        policy gradient computation.

        Args:
            prompts: List of B formatted prompts.

        Returns:
            A list of B lists, each containing G dicts with keys:
            ``smiles``, ``cot_trace``, ``cumulative_logprob``,
            ``token_logprobs``.
        """
        self._ensure_engine()

        try:
            from vllm import SamplingParams
        except ImportError:
            raise ImportError("vLLM is required for generate_with_logprobs.")

        params = SamplingParams(
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            max_tokens=self.config.max_tokens,
            n=self.config.group_size,
            stop=self.config.stop_sequences,
            logprobs=1,
        )

        outputs = self._llm.generate(prompts, params)

        results: list[list[dict]] = []
        for request_output in outputs:
            group: list[dict] = []
            for completion in request_output.outputs:
                raw_text = completion.text
                full_text = raw_text + "</answer>"
                smiles = extract_smiles_from_answer(full_text)

                # Extract per-token logprobs.
                token_logprobs: list[float] = []
                if completion.logprobs is not None:
                    for logprob_dict in completion.logprobs:
                        if logprob_dict:
                            # Take the logprob of the chosen token.
                            token_logprobs.append(
                                next(iter(logprob_dict.values())).logprob
                            )

                group.append({
                    "smiles": smiles,
                    "cot_trace": full_text,
                    "cumulative_logprob": completion.cumulative_logprob,
                    "token_logprobs": token_logprobs,
                })
            results.append(group)

        return results

    @staticmethod
    def extract_cot_and_answer(text: str) -> tuple[str, str]:
        """Split generated text into chain-of-thought and answer.

        Args:
            text: Full generated text potentially containing
                ``<answer>...</answer>`` tags.

        Returns:
            Tuple of ``(chain_of_thought, smiles)``. If no answer tag
            is found, the full text is returned as chain-of-thought
            with an empty SMILES string.
        """
        match = _COT_ANSWER_SPLIT.search(text)
        if match:
            cot = match.group(1).strip()
            smiles = match.group(2).strip()
            return cot, smiles
        return text.strip(), ""
