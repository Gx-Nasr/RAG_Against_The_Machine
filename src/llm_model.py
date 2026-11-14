from transformers import AutoModelForCausalLM, AutoTokenizer


class LlmModel:
    def __init__(self):
        self.model_name = "Qwen/Qwen3-0.6B"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name)

    @staticmethod
    def system_prompt(query: str, chunks: list[str]) -> str:
        context_text = "\n\n---\n\n".join(chunks)

        prompt = f"""You are a precise and reliable AI assistant. Your task is to answer the user's question using ONLY the provided context chunks.
Rules:
1. If the answer cannot be found within the context, state clearly: "I cannot find the answer in the provided context."
2. Do not use any outside knowledge or make assumptions.
3. Keep your answer concise, direct, and strictly based on the facts presented in the context.

Context:
{context_text}

    """

        messages = [
                    {
                        "role": "system", 
                        "content": prompt
                    },
                    {
                        "role": "user", 
                        "content": query
                    }
                ]

        return messages

    def answer_generater(self, query: str, chunks: list[str]):
        messages = self.system_prompt(query=query, chunks=chunks)

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
        )

        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=32768
        )

        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()


        try:
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

        return content

