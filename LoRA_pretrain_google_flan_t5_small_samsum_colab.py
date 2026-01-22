# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.16.2
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# + [markdown] id="ac61f147-1d3a-4d37-b557-5b14cd21aad6"
# ## PreTraining and FineTuning 'Google/Flan-T5-small' against 'samsum' dataset

# + id="f0223e02-594f-4d0c-b75a-5cae0c23a1fb"
PYDEVD_DISABLE_FILE_VALIDATION = 1

# + id="ebbec7e8-08f5-4d62-a485-1cfcbae8b67d"
from google.colab import drive
drive.mount('/content/gdrive')

# + id="0702f71b-40b9-4317-924b-fe58c9b3bded" outputId="c0ba9f37-4f39-4f9e-cedc-fc2662282bae"
# %load_ext autoreload
# %autoreload

# + id="5122de91-1949-4b9c-a2a1-bfdfda358989"
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
# %matplotlib inline

import warnings
warnings.filterwarnings('ignore')

# + [markdown] id="MT2yJYsfNm0q"
# <h3>Import Packages</h3>

# + id="733c9b9f-082c-49ba-8874-69310d7b0adc"
list_of_packges = ['datasets',
                   'torch',
                   'torchdata',
                   'transformers',
                   'evaluate',
                   'rouge_score',
                   'peft',
                   'bitsandbytes',
                   'sentencepiece',
                   'accelerate',
                   'trl']

import os
with open('requirements_colab_hf.txt','w') as f:
  for ip in list_of_packges:
    f.write(ip)
    f.write(os.linesep)
  f.close()

# !pip install -r 'requirements_colab_hf.txt'

# + id="b42e991b-6c1e-4b68-9b89-315ec7fff205" outputId="dedea68e-2894-4cb2-a389-782e96944c14"
# HF_TOKEN=os.environ.get('HF_WRITE')
# print(HF_TOKEN)
# from huggingface_hub import notebook_login
# notebook_login()

# + id="67d717de-49c9-4389-bff8-88ff98db4548"
## HF collect (or care about) any personally identifiable information
# from transformers.utils import send_example_telemetry
# send_example_telemetry("image_captioning_blip_notebook", framework="pytorch")

# + id="dfc2b549-ed4d-4317-85b8-afc8fbaa2e69" outputId="efe6773e-504b-4967-b735-b41f17c4046c"
import torch
## Storing ID of current CUDA device
cuda_id = torch.cuda.current_device()
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

print(f"device: {device}")
print(f"Is CUDA supported by this system? {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"ID of current CUDA device: {cuda_id}")
print(f"Name of current CUDA device: {torch.cuda.get_device_name(cuda_id)}")

# + [markdown] id="8165b87f-4764-4da6-a8ab-73abf25ef616"
# ### Load the training and test datasets to be fine-tuned with the Tokenizer

# + id="d2431cd1-8c48-42b4-abb6-9d1857927f47"
# Load image captioning dataset
from datasets import load_dataset
from datasets import load_metric
dataset_id = "samsum"   # another dataset - yahoo_answers_qa

# + colab={"referenced_widgets": ["01f7c73f948a4689b1a3d2c354083053", "3e5d9dc4b2cf46239e87411b150c9698", "284ed742d476401e97376fb5430c65a1"]} id="b5da9b31-f12d-4f84-90e9-888087dcdf54" outputId="0d126ff6-a249-441d-f951-28c990b2bfe2"
# download dataset
dataset=load_dataset(dataset_id)

# + [markdown] id="a6bd4023-7fee-4d35-a428-377a40ec9906"
# ### Data Exploration

# + id="771f45cf-9a77-4f06-a407-6b6ce555aef8" outputId="89b9e254-1ab9-4bad-a78e-07de2545ba0b"
print(dataset.column_names)
print(dataset.keys())

# + id="ce928049-7e37-43ad-a8f8-689dbe6cf7b0" outputId="6b242ab7-0f95-4e93-9331-32257e9c65b2"
## get each dataset into separate sets and continue
train_set = dataset['train']
test_set = dataset['test']
val_set = dataset['validation']
print(train_set.shape, test_set.shape, val_set.shape)

# + id="1d4cec2e-cb71-472c-ab07-bf18a9c73d7c" outputId="c1ecea6e-d729-4160-d784-34f9fb36b622"
train_set[0]

# + [markdown] id="e4d4d83a-accf-4935-bee5-3e761cbf24d8"
# ### load google/flan-t5-small and pretrain / finetune

# + id="fd082e1a-d7da-4b2a-89fa-3d10966a7b99"
# load model
from transformers import AutoModelForSeq2SeqLM
model_name = "google/flan-t5-small"
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
model.config.pretraining_tp = 1

# + [markdown] id="013b563f-8771-4a19-bb02-fda1880caae1"
# ### tokenizer settings

# + id="1c845063-a53e-48cc-8d24-5f8508bd2f4b"
# tokenizer settings
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# setting PADDING instructions for Tokenizer
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"


# + [markdown] id="c1d11607-2d93-4483-ba30-26ab263650b5"
# ### prompt instructions for this dataset - instructions change with set used

# + id="9074b147-4dcb-445d-ac33-fdcb78ace964"
# Columns  - ['id', 'dialogue', 'summary']
# prompt instructions for this dataset - instructions change with set used
def prompt_template(sample):
  """Add prefix to each sentence, tokenize and set label"""
  return f"""
  ### Instruction:
  Use the Task below and the Input given to write the Response

  ### Task:
  Please Summarize the dialogue

  ### Input:
  {sample['dialogue']}

  ### Response:
  {sample['summary']}
  """



# + id="1468ba5e-4eed-49f9-a7de-4c518b629e5e"
# PEFT config
from peft import LoraConfig

peft_config = LoraConfig(
  lora_alpha=16,
  lora_dropout=0.1,
  target_modules=["q","v"],
  r=64,
  bias = "lora_only",                  # bias="lora_only",  "none"
  task_type=TaskType.SEQ_2_SEQ_LM,     # task_type=TaskType.SEQ_2_SEQ_LM # FLAN-T5 task_type='CAUSAL_LLM',
)

# + id="13559097-a569-4efe-997c-a739cf2f8ef8"
# weight_decay = 0.011,
# Create the Trainer
from transformers import TrainingArguments
from transformers import pipeline
import evaluate
import accelerate
metric = evaluate.load("rogue")

trainingArgs = TrainingArguments(
  output_dir='output',
  num_train_epochs=1,       # 3
  auto_find_batch_size=True,
  per_device_train_batch_size=8,
  save_strategy='epoch',
  evaluation_strategy='epoch',
  per_device_eval_batch_size=4,
  # save_total_limit=3,     # 3
  push_to_hub=False,
  learning_rate=2e-4,
  # logging_steps=2,        # 2
  # max_steps=10,           # 10
)

# + id="ae1690b6-54e3-4ac9-ba22-469286d490ff" outputId="a80f982b-81ed-4c0a-d573-92142e43061f"
# Supervised FineTuning Trainer
from trl import SFTTrainer
trainer = SFTTrainer(
  model = model,
  train_dataset=train_set,
  eval_dataset=val_set,
  peft_config=peft_config,
  tokenizer=tokenizer,
  packing=True,
  formatting_func=prompt_template,
  args=trainingArgs,
  max_seq_length=512,   # default is 512
)

# + [markdown] id="b790980e-0487-4549-8f42-fbf6977a1a74"
# ### Train Model

# + id="50001398-ead4-41ff-b1eb-806e8895f72d" outputId="d76def14-e158-462c-8fea-061b308f84f4"
## Train model
trainer.train()

# + [markdown] id="fd2eb651-dac6-4dc8-950d-aedb38dc69e9"
# ### Save Model locally

# + id="a9c505fd-8f03-4678-a62d-0e676d7ed97f"
# save pretrained model to a different name on local directory
## model.save_pretrained("my-awesome-model", config=config)
save_pretrained_to = "./flan_t5_small_pretrained_samsum_dataset"
tokenizer.save_pretrained(save_pretrained_to)

# + [markdown] id="f6eb6c22-edf7-47ae-9e4c-775298bbd4ba"
# ### Using the WRITE token push your model to Huggingface_Hub

# + id="d208ea06-2e89-4c7e-bded-f1aaf0a3994d"
# ## write token
# print(os.environ.get('HF_WRITE'))
# notebook_login()

# + id="b9366a06-0740-4e22-8ec3-c20566c29bba"
### https://huggingface.co/docs/transformers/model_sharing
### REF: https://www.datacamp.com/tutorial/flan-t5-tutorial
## save tokenizer and create model card

## CHECK STEPS in abive links BEFORE SAVING MODEL TO HUB
# tokenizer.save_pretrained()
# config = {"num_channels": 3, "hidden_size": 32, "num_classes": 10}
# model = Model(config=config)
## push to the hub
# model.push_to_hub("my-model", config=config)
## create model card
# trainer.create_model_card()
## push results to hub
# trainer.push_to_hub()

# + [markdown] id="159b6453-73dd-467a-9a30-2feb2266d7cd"
# ### To use uploaded dataset, use notebook_login with READ token

# + id="1446f5b9-0636-416f-ab9d-801edcdfcfbc"
# # Read token
# print(os.environ.get('HF_READ'))
# notebook_login()

## reload
## model = <model-name>.from_pretrained("username/<model-name-saved-to-by-HF>")

# + [markdown] id="827e3d20-4ebc-45b6-bfd6-0ef76d40c789"
# ### load model from local directory

# + id="2b6430df-388d-45aa-8302-59a0deeae733"
last_checkpoint = "./output/checkpoint-10"
last_checkpoint = "./flan_t5_small_pretrained_samsum_dataset"
fine_tuned_model = AutoModelForSeq2SeqLM.from_pretrained(last_checkpoint, local_files_only=True)
tuned_tokenizer = AutoTokenizer.from_pretrained(last_checkpoint)

# + [markdown] id="39db3329-f13f-426e-862f-c003802b48f6"
# ### select one sample from test set to verify

# + id="2eecde9f-fd46-4e3e-a202-33bedec61ad5"
# select a random test sample  -- selects only one
from random import randrange
sample = test_set[randrange(len(test_set))]

# sample is a dict with dict_keys(['id', 'dialogue', 'summary'])
print(f"dialogue: \n{sample['dialogue']}", end="\n\n")

# + id="b5241d98-2ad0-47ac-a828-992a1fc0db13"
inputs = tuned_tokenizer(sample["dialogue"], return_tensors="pt")
output = fine_tuned_model.generate(**inputs, max_new_tokens=300)      # set max_new_tokens to limit
## print outputs
answer = tuned_tokenizer.decode(output[0])
print(answer)

# + [markdown] id="b3e41f1e-42e7-442d-9407-63bb12c4cc91"
# ### Inference test set

# + id="7bac3d31-1787-42c2-8a36-6d8544690382"
# import pandas as pd
# df=pd.DataFrame.from_dict(sample, orient='index').T
# df.head()
res_input = tuned_tokenizer(test_set["dialogue"], return_tensors="pt", truncation=True, padding=True)
res_output = fine_tuned_model.generate(**res_input, max_new_tokens=500)
print(f"flan-t5-small summary:\n{res_output[0]['summary_text']}")

# + id="31a4da10-a31a-4192-8a00-5c91657d7c57"
# execute below code to inference test model
from transformers import pipeline

# summarizer = pipeline("summarization", model="your model path in huggingface-hub")
summarizer = pipeline(task="summarization", model=fine_tuned_model)

# select a random test sample
sample = test_set[randrange(len(test_set))]
print(f"dialogue: \n{sample['dialogue']}\n---------------")

# summarize dialogue
res = summarizer(sample["dialogue"])

print(f"flan-t5-small summary:\n{res[0]['summary_text']}")

# + id="d35c7a2e-a032-4d33-a0fb-ebed74cf28e5"
test_data = test_set.to_pandas()
input_dialogue = test_data['dialogue'].values.tolist()
input_summary = test_data['summary'].values.tolist()

# + id="558f09f7-9910-40e6-9ce9-78b6f75098f8"
## REF https://medium.com/geekculture/pipelines-for-performant-inferences-with-hugging-face-5140300522de
from transformers import pipeline
def predict_using_pipelines(dialogue):
    def dialog_summa_pair_data():
        for d1 in dialogue:
            yield d1

    # https://huggingface.co/docs/transformers/pad_truncation
    pipe = pipeline("summarization",
                    model=fine_tuned_model,
                    tokenizer=tuned_tokenizer,
                    truncation="do_not_truncate", # must use this setting
                    # padding=True,    # error use any value
                    # max_length=66,   # ignore warnings - don't set: since truncation="do_not_truncate"
                    device=-1)         # device -1 for CPU
    completion = []
    for out in pipe(dialog_summa_pair_data(), batch_size=1):
        # print(type(out), out[])
        completion.append(out[0]['summary_text'])
    return completion


# + id="24c96fe1-3e9c-481f-b61d-fe42492155df" outputId="e52822cc-3fce-436d-e3ff-9a868d406f58"
outputs = predict_using_pipelines(dialogue=input_dialogue[:2])

# + id="be7cd526-5f93-4638-a033-ce2ccb0023e8" outputId="1f779cde-6cd0-4832-cd49-7e1a0aa870d6"
outputs[0]['summary_text']

# + id="f9f456ea-6082-49f7-aafa-f0547ea10f6a" outputId="54d07cb6-0a71-4cce-d795-a8a1528993ea"
outputs

# + id="0f63a63d-e853-4486-bd2a-fa5b64a6b851" outputId="ce352a1d-24ed-4401-ef0f-084e32e47263"
# s = pd.DataFrame.from_dict(outputs, orient='columns')
# s = pd.Series(outputs)
s = pd.DataFrame.from_dict(outputs, orient='columns')
s.columns=['Predicted']
s

# + id="9a4f3c19-bfc4-4fc4-ac1e-14c923cfc6d7" outputId="eafe4167-2f78-4f24-ce0d-e31a494514be"
print(outputs[1], '\n', input_summary[1])

# + [markdown] id="68c4b8b3-c8d5-4396-b61d-ad5ddfc53477"
# [Fabiano Falcão - Metrics for evaluating summarization of texts performed by Transformers: how to evaluate the quality of summaries](https://fabianofalcao.medium.com/metrics-for-evaluating-summarization-of-texts-performed-by-transformers-how-to-evaluate-the-b3ce68a309c3)

# + [markdown] id="5dda3938-0790-4a48-b055-d42b454e8a99"
# ### Calculate Metric - Rouge Score

# + [markdown] id="7d30d8d6-0d8d-4ff5-a621-081f07f47b7d"
# **ROUGE-1:** also known as unigram, measures the overlap of unigrams (individual words) between the generated summary and the reference summary. It calculates the proportion of words in the generated summary that are also present in the reference summary. Example: Reference text: “The cat is on the rug” Generated text: “The dog is on the rug” ROUGE-1 = 3/5 = 0.6.
#
# **ROUGE-2:** also known as bigram, measures the overlap of bigrams (pairs of consecutive words) between the generated summary and the reference summary. It calculates the proportion of bigrams in the generated summary that are also present in the reference summary.
#
# **ROUGE-L:** measures the similarity between the word sequence of the generated abstract and the reference abstract using the longest sequence of words in common. Unlike ROUGE-1 and ROUGE-2, which use a simple word count approach, ROUGE-L uses a string matching approach.
#
# **ROUGE-Lsum:** is a variation of ROUGE-L that divides the generated summary and the reference summary into sentence units and measures the similarity between these sentence units.

# + id="839a4b88-dfcf-4881-99f9-dd134218fc7a" outputId="da40e17e-9457-4c44-85a8-150751a60cfb"
from evaluate import load

# Load the ROUGE metric
import evaluate
rouge = evaluate.load('rouge')
# candidates = ["Summarization is cool","I love Machine Learning","Good night"]
# references = [["Summarization is beneficial and cool","Summarization saves time"],
# ["People are getting used to Machine Learning","I think i love Machine Learning"],
# ["Good night everyone!","Night!"]]
results = rouge.compute(predictions=s['Predicted'], references=test_data['summary'][:2])
print(results)

# + id="956ebc05-8dab-4096-9813-7dbfefaa991b" outputId="583c8d69-8c23-4bbe-ead8-da2b9871d092"
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
# reference = [['this', 'is', 'a', 'test'], ['this', 'is' 'test']]
# candidate = ['this', 'is', 'a', 'test']
# score = sentence_bleu(test_data['summary'][:2], s['Predicted'])
score = corpus_bleu(test_data['summary'][:2], s['Predicted'])
print(score)

# + [markdown] id="U1knCsowPX_B"
# ### Calculate Metric - BLUE Score

# + [markdown] id="7fc2dc3f-c3d9-4e91-aa89-170aaff2643d"
# **BLEU** (Bilingual Evaluation Understudy)
# BLEU a metric used to evaluate the quality of machine translation from one language to another. However, it can also be used to evaluate the quality of automatic text summarization.
#
# The BLEU metric compares the template-generated text to the reference text (either the original text or a shortened version of the original text) and assigns a score based on word overlap between the two texts.
#
# The **BLEU** score ranges from 0 to 1. The closer to 1, the better the quality of the summary. To calculate the BLEU score, we use a formula that takes into account the amount of overlapping words between the generated text and the reference text.
#
# The more words in common, the higher the BLEU score.

# + colab={"referenced_widgets": ["7461e89f6b1046da99b07d4617523bae", "a9365eecf263414ab4056d93180c1e3f", "97ea342dc78a405b87c6c3f4bbbdd45c"]} id="67b2cb54-a049-4d31-808f-477a4d4933bf" outputId="b33599cf-0bf1-4c11-89f8-11371eabcc52"
## https://huggingface.co/spaces/evaluate-metric/bleu
bleu = evaluate.load("bleu")
results = bleu.compute(predictions=s['Predicted'], references=test_data['summary'][:2])
print(results)

# + id="c36f038b-5981-402a-863b-4251e69a419e"
# from bert_score import score

# hypotheses = ["A brown fox jumps over a dog"]
# references = ["A quick brown dog jumps over the lazy fox"]
# P, R, F1 = score(hypotheses, references)

# + id="1ce9ce73-77b4-48d5-a761-fd200ea4e65a"

