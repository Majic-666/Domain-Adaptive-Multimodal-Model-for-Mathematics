import os
import subprocess
import sys

def main():
    DS_CONFIG_PATH = " "
    DATA_PATH = " "
    OUTPUT_DIR = " "


    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ["HF_HUB_OFFLINE"] = "1"        


    cmd = [
        "deepspeed",
        "--num_gpus=2",
        "--module", "align_anything.trainers.text_to_text.sft",


        "--ds_cfgs.ds_config_path", DS_CONFIG_PATH,


        "--model_name_or_path", "Qwen/Qwen2.5-Math-7B-Instruct",
        "--model_template", "qwen2",
        "--trust_remote_code", "True",


        "--data_cfgs.train_datasets", DATA_PATH,
        "--logger_cfgs.output_dir", OUTPUT_DIR,


        "--train_cfgs.epochs", " ",
        "--train_cfgs.per_device_train_batch_size", "  ",
        "--train_cfgs.gradient_accumulation_steps", " ",
        "--train_cfgs.learning_rate", " ",
        "--train_cfgs.eval_interval", " ",
        "--train_cfgs.save_interval", " ",


        "--train_cfgs.fp16", "True",
        "--train_cfgs.bf16", "False",


        "--lora_cfgs.use_lora", "True",
        "--lora_cfgs.r", "16",
        "--lora_cfgs.target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",

        "--bnb_cfgs.use_bnb", "True",
        "--bnb_cfgs.load_in_4bit", "True",
        "--bnb_cfgs.bnb_4bit_compute_dtype", "float16",
    ]


    print("\n" + "="*60)
    print(f"🚀 启动训练... (配置: {DS_CONFIG_PATH})")
    print("="*60 + "\n")

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 训练失败，退出码: {e.returncode}")
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        print("\n🛑 用户停止")

if __name__ == "__main__":
    main()
