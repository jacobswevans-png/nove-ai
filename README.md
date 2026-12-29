# NOVE AI

NOVE AI is an experimental, independently developed language-model and chatbot project.

## Project goal

Build a small language model from scratch, learn how training works, and later connect the trained model to a ChatGPT-inspired chat interface.

## Current stage

Stage 1: a tiny character-level Transformer that can be trained on a plain-text dataset.

This is an educational prototype, not a ChatGPT-scale model. Training a capable large model from scratch requires substantial data and computing resources. The project starts small and free, using Google Colab's available notebook runtime where possible.

## Train in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Create a new notebook.
3. In the notebook, clone this repository:
   `!git clone https://github.com/jacobswevans-png/nove-ai.git`
4. Change into the repository folder:
   `%cd nove-ai`
5. Install dependencies:
   `!pip install -r requirements.txt`
6. Add a UTF-8 plain-text training file at `data/training.txt`.
7. Run:
   `!python train.py --input data/training.txt --steps 1000`

The training script saves a checkpoint in `checkpoints/`.

## Dataset guidance

Use text you created yourself or have permission to use. Do not include private personal information. Keep a backup of your dataset.

## Roadmap

- [x] Create the project repository
- [x] Add a tiny Transformer training prototype
- [ ] Train and inspect the first checkpoint
- [ ] Add text generation and evaluation
- [ ] Build the NOVE AI chat interface
- [ ] Connect the interface to the model

## Licence

No licence has been added yet. All rights remain with the respective authors unless a licence is added.
