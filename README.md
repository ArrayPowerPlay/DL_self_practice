# Deep Learning Self-Practice

A collection of PyTorch notebooks and a small reusable helper package (`my_nlp_project` / `utils/spy.py`) for practicing deep learning, sequence modeling, Transformers, Vision Transformers, and NLP pretraining/fine-tuning.

## Repository Structure

```text
DL_self_practice/
├── setup.py                              # Package metadata for my_nlp_project (v0.1.0)
├── utils/
│   ├── __init__.py                       # Re-exports helpers from utils.spy
│   └── spy.py                            # Training utilities, datasets, RNN/Attention/Transformer/ViT/BERT modules
├── data/
│   └── gutenberg_book.txt                # Text corpus included in the repository
├── Recurrent_Neural_Networks/
│   ├── rnn.ipynb                         # RNN language model for word prediction
│   ├── attention.ipynb                   # Attention mechanisms notebook
│   └── machine_translation.ipynb         # Seq2Seq machine translation notebook
├── Transformer/
│   ├── machine_translation/
│   │   └── machine_translation.ipynb     # Transformer for French-English translation (fra-eng)
│   └── vision_transformer/
│       ├── vision-transformer.ipynb      # ViT for FashionMNIST and CIFAR-10 classification
│       ├── ViTCIFAR10_checkpoint.pt      # Saved ViT checkpoint for CIFAR-10
│       ├── ViTfashion_MNIST_checkpoint.pt# Saved ViT checkpoint for FashionMNIST
│       ├── cifar10_predictions.png       # Sample CIFAR-10 prediction visualization
│       └── fashion_mnist_predictions.png # Sample FashionMNIST prediction visualization
└── NLP/
    ├── pretraining/
    │   ├── byte_pair_encoding.ipynb      # Byte Pair Encoding (BPE)
    │   ├── cosine_scheduler.ipynb        # Cosine learning rate scheduler
    │   ├── skip_gram_model.ipynb         # Skip-gram with negative sampling
    │   ├── pretraining_word2vec.ipynb    # Word2Vec pretraining
    │   ├── word_similarity_anology.ipynb # Word similarity and analogy with pretrained vectors
    │   ├── dataset_for_BERT.ipynb        # NSP and MLM dataset preparation for BERT
    │   ├── BERT.ipynb                    # BERT encoder, MLM, and NSP architecture
    │   └── pretraining_BERT.ipynb        # Pretraining BERT and extracting text representations
    └── applications/
        ├── sentiment_analysis_dataset.ipynb
        ├── sentiment-analysis-RNN.ipynb  # Sentiment analysis with RNN + pretrained embeddings
        ├── sentiment_analysis_CNN.ipynb  # Sentiment analysis with TextCNN
        ├── inference_dataset.ipynb       # SNLI dataset loading
        ├── inference_attention.ipynb     # Natural language inference with attention
        └── inference_BERT.ipynb          # Fine-tuning small BERT for NLI on SNLI
```

> **Note:** Although `.gitignore` lists `data`, `my_nlp_project.egg-info`, `utils/__pycache__`, and `utils/__init__.py`, those paths (including compiled `.pyc` files and `my_nlp_project.egg-info/`) are currently tracked in git.

## Key Helper Module (`utils/spy.py`)

`utils/spy.py` collects shared building blocks used across notebooks:

- **Training & evaluation:** `Module`, `Classifier`, `Trainer`, `RNNTrainer`, `Animator`, `Accumulator`, `try_all_gpus`, `accuracy`, `evaluate_accuracy`, `train_batch`, `train`, `bleu`.
- **Vision & sequence models:** `PatchEmbedding`, `ViTMLP`, `ViTBlock`, `ViT`, `Encoder`, `Decoder`, `EncoderDecoder`, `Seq2SeqEncoder`, `Seq2SeqDecoder`, `Seq2Seq`.
- **Attention & Transformer:** `DotProductAttention`, `AdditiveAttention`, `AttentionDecoder`, `Seq2SeqAttentionDecoder`, `MultiHeadAttention`, `PositionalEncoding`, `PositionWiseFFN`, `AddNorm`, `TransformerEncoderBlock`, `TransformerEncoder`, `TransformerDecoderBlock`, `TransformerDecoder`.
- **NLP & BERT:** `Vocab`, `TokenEmbedding`, `BERTEncoder`, `MaskLM`, `NextSequencePred`, `BERTModel`, `tokenize`, `truncate_pad`, `_WikiTextDataset`, `SNLIDataset`, and sentiment/SNLI prediction helpers.
- **Data loaders:** `FashionMNIST`, `CIFAR10`, `CIFAR100`, `MachineTranslation`, `load_data_ptb`, `load_data_wiki`, `load_data_imdb`, `load_data_snli`.

## Prerequisites

- Python `>=3.8`
- Core dependencies declared in `setup.py`:
  - `torch>=2.0.0`
  - `requests`
  - `scikit-learn`
- Additional libraries imported in `utils/spy.py` and notebooks:
  - `torchvision`, `datasets`, `matplotlib`, `tqdm`, `IPython`

## Setup and Usage

1. Install the local package in editable mode from the repository root:

   ```bash
   pip install -e .
   ```

2. Install the extra libraries used by `utils/spy.py` and the notebooks if they are not already available in your environment:

   ```bash
   pip install torchvision datasets matplotlib tqdm ipython jupyter
   ```

3. Open and run the desired notebook with Jupyter:

   ```bash
   jupyter notebook
   ```

> **Note:** Several notebooks (such as `Recurrent_Neural_Networks/rnn.ipynb`, `Transformer/machine_translation/machine_translation.ipynb`, and `Transformer/vision_transformer/vision-transformer.ipynb`) include setup cells written for Colab that clone this repository from GitHub before importing `utils`. When running locally, you can skip the clone cell if `my_nlp_project` is installed via `pip install -e .`.

## Datasets Referenced

Datasets are loaded via `torchvision`, Hugging Face `datasets`, or downloaded in `utils/spy.py`:

- **Vision:** FashionMNIST, CIFAR-10, CIFAR-100
- **NLP & Translation:** `Salesforce/wikitext` (`wikitext-2-v1`), Penn Treebank (`ptb.zip`), IMDB (`aclImdb_v1.tar.gz`), SNLI (`snli_1.0.zip`), French-English Anki data (`manythings.org/anki/`), GloVe / fastText pretrained vectors, and the local `data/gutenberg_book.txt` file.
