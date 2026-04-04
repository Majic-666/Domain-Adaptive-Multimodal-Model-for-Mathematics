import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

def generate_output():
    BASE_MODEL = " "

    LORA_PATH = " " 
    
    os.environ["HF_HUB_OFFLINE"] = "1"

    print("⏳ 正在加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    print("⏳ 正在加载基座模型 (FP16)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )

    print(f"⏳ 正在挂载微调权重 ({LORA_PATH})...")
    model = PeftModel.from_pretrained(base_model, LORA_PATH)
    model.eval() 
    print("✅ 模型准备就绪！\n")
    print("=" * 60)


    user_input = """ """

    print(f"❓ 【你的输入】:\n{user_input}\n")
    print("-" * 60)


    messages = [{"role": "user", "content": user_input}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    print("🧠 模型正在疯狂计算中...")
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens= , 
            pad_token_id=tokenizer.eos_token_id
        )


    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    # ================= 4. 输出结果 =================
    print(f"✨ 【模型的输出预测】:\n{response}")
    print("=" * 60)

if __name__ == "__main__":
    generate_output()
