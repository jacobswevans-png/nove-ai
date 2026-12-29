# NOVE AI

NOVE AI is an experimental language-model project. The current version is a small character-level Transformer built with PyTorch and trained from scratch.

## Honest capability note

This prototype is for learning and experimentation. It is not comparable to ChatGPT and will not reliably answer general questions. A small model trained on a small corpus mainly learns character and text patterns. Better results require diverse, high-quality training data, suitable tokenisation, more compute, and repeated evaluation.

## Train using free Google Colab

1. Open [Google Colab](https://colab.research.google.com/) in your browser.
2. Create a new notebook.
3. Clone the repository:
   `!git clone https://github.com/jacobswevans-png/nove-ai.git`
4. Enter the project folder:
   `%cd nove-ai`
5. Install dependencies:
   `!pip install -r requirements.txt`
6. Add your UTF-8 text corpus at `data/training.txt`. Use varied material you wrote yourself or are licensed to use.
7. Start with a short run:
   `!python train.py --input data/training.txt --steps 200 --batch-size 8 --eval-interval 25`
8. If the run is stable and Colab has enough memory, try a longer run:
   `!python train.py --input data/training.txt --steps 1000 --batch-size 16 --eval-interval 100`
9. Generate a sample:
   `!python generate.py --prompt "Hello!" --max-new-tokens 200`

The training script automatically uses a CUDA GPU when one is available; otherwise it runs on CPU. A free Colab GPU is not guaranteed. The best validation checkpoint is saved to `checkpoints/nove-small.pt`.

## Dataset quality matters

- Add many distinct paragraphs and examples; do not just copy the same short text repeatedly.
- Include varied topics, clear explanations, and natural question-and-answer examples.
- Use only text you created or have permission to use.
- Do not include private or identifying personal information.
- Keep a backup of your dataset.
- A lower training loss does not by itself prove that the model can answer new questions. Check its outputs on prompts that were not copied from the training file.

## Current roadmap

- [x] Create the repository and small Transformer
- [x] Add text generation
- [x] Improve training stability and validation
- [ ] Build a larger, varied, authorised training corpus
- [ ] Evaluate generations on unseen prompts
- [ ] Improve tokenisation and model architecture
- [ ] Build a chatbot interface
- [ ] Connect the interface to a model-serving backend

## Licence

No licence has been added yet. All rights remain with the respective authors unless a licence is added.
