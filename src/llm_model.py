
from typing import Any, Dict, List
from transformers import AutoModelForCausalLM, AutoTokenizer


class LlmModel:
    """Load and manage the language model used for answer generation."""

    def __init__(self) -> None:
        """Initialize the tokenizer and causal language model."""
        self.model_name: str = "Qwen/Qwen3-0.6B"
        self.tokenizer: Any = AutoTokenizer.from_pretrained(self.model_name)
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            self.model_name
        )

    @staticmethod
    def system_prompt(query: str, chunks: List[str]) -> List[Dict[str, str]]:
        """Build the system and user messages from the query and context."""
        context_text: str = "\n\n---\n\n".join(chunks)

        prompt: str = (
            "You are a precise and reliable AI assistant. Your task is to "
            "answer the user's question using ONLY the provided context "
            "chunks.\n"
            "Rules:\n"
            "1. If the answer cannot be found within the context, state "
            'clearly: "I cannot find the answer in the provided context."\n'
            "2. Do not use any outside knowledge or make assumptions.\n"
            "3. Keep your answer concise, direct, and strictly based on the "
            "facts presented in the context.\n\n"
            "Context:\n"
            f"{context_text}\n\n"
        )

        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": prompt,
            },
            {
                "role": "user",
                "content": query,
            },
        ]

        return messages

    def answer_generater(self, query: str, chunks: List[str]) -> str:
        """Generate an answer using the provided context chunks."""
        messages: List[Dict[str, str]] = self.system_prompt(
            query=query,
            chunks=chunks,
        )

        text: str = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        model_inputs: Any = self.tokenizer(
            [text], return_tensors="pt"
        ).to(self.model.device)

        generated_ids: Any = self.model.generate(
            **model_inputs,
            max_new_tokens=32768,
        )

        output_ids: List[int] = generated_ids[0][
            len(model_inputs.input_ids[0]):
        ].tolist()

        try:
            index: int = (
                len(output_ids) - output_ids[::-1].index(151668)
            )
        except ValueError:
            index = 0

        content: str = self.tokenizer.decode(
            output_ids[index:],
            skip_special_tokens=True,
        ).strip("\n")

        return content
