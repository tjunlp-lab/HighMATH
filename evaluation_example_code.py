import os
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

model_name = ""
device = "cuda" # the device to load the model onto

sampling_params = SamplingParams(max_tokens=,temperature=, top_p=, top_k=)
llm = LLM(model=model_name)

tokenizer = AutoTokenizer.from_pretrained(model_name)


def write_file(path,data):
    with open(path, 'a', encoding='utf-8') as file:
        file.write(json.dumps(data, indent=4, ensure_ascii=False) + "\n")

def call_engine_vllm(prompt):
    messages = [
        {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
        {"role": "user", "content": prompt}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    output = llm.generate(text, sampling_params)
    response = output[0].outputs[0].text
    return response

def call_engine(prompt):
    # CoT
    messages = [
        {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
        {"role": "user", "content": prompt}
    ]


    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=2048
        # pad_token_id=tokenizer.eos_token_id
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response

def run(rootdir, save_dir):
    fnames_list = []
    count = 0
    for subdir, dirs, files in os.walk(rootdir):
        for file in files:
            fnames_list.append(os.path.join(subdir, file))
            with open(os.path.join(subdir, file), 'r', encoding="utf-8") as fp:
                try:
                    problem_data = json.load(fp)
                except Exception as e:
                    print(f"Error loading JSON from {file}", e)
                    raise e
                model_output = call_engine_vllm(problem_data["problem"])
                new_exam = {
                    "problem":problem_data["problem"],
                    "level":problem_data["level"],
                    "type":problem_data["type"],
                    "steps":problem_data["steps"],
                    "AI-response":model_output,
                    "answer":problem_data["answer"],
                    # "last_answer":problem_data["last_answer"],
                }
                file_type = os.path.basename(subdir)
                save_path1 = os.path.join(save_dir, file_type)
                if not os.path.isdir(save_path1):
                    os.makedirs(save_path1)
                save_path2 = os.path.join(save_path1, file)

                write_file(save_path2, new_exam)
                count += 1


def main():
    rootdir = ""
    savedir = ""
    run(rootdir, savedir)


if __name__ =='__main__':
    main()


