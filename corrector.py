# corrector.py (병렬 GPU 처리용 완전 수정 버전)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class LLMCorrector:
    def __init__(self, model_name, device="cuda"):
        self.model_name = model_name
        self.device = torch.device(device)

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.tokenizer.padding_side = "left"

        # Model (명시적 GPU 지정)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if "cuda" in device else torch.float32
        ).to(self.device)

        self.model.eval()

    def correct(self, input_text):
        prompt = f"""다음 문장을 더 자연스럽고 명확하게 고쳐줘. 의미는 바꾸지 말고 표현만 다듬어줘:\n\n{input_text}\n\n교정:"""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
            padding="max_length"
        ).to(self.device)

        # 일부 모델에서는 token_type_ids를 제거해야 함
        if "token_type_ids" in inputs:
            inputs.pop("token_type_ids")

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            temperature=0.7,
            top_p=0.95
        )

        decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return decoded.replace(prompt, "").strip()
