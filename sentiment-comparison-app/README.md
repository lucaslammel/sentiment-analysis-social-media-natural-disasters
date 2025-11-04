# Sentiment Comparison App

This project implements a sentiment analysis application that compares different models for sentiment classification, including VADER, BERT, and DistilBERT. The application is designed to facilitate the evaluation of sentiment analysis techniques on a dataset of tweets.

## Project Structure

```
sentiment-comparison-app
├── src
│   ├── main.py                  # Entry point for the application
│   ├── vader_bert.py            # Functions for VADER and BERT sentiment analysis
│   ├── bert_fine_tuning.py      # Functions for fine-tuning a BERT model
│   ├── distilbert_fine_tuning.py # Functions for fine-tuning a DistilBERT model
│   ├── distilbert_base.py       # Functions for sentiment analysis using pre-trained DistilBERT
│   └── utils
│       └── __init__.py          # Utility functions and shared configurations
├── data
│   └── training.1600000.processed.noemoticon.csv # Dataset for training and evaluation
├── requirements.txt             # Project dependencies
└── README.md                    # Project documentation
```

## Installation

To set up the project, clone the repository and install the required dependencies:

```bash
git clone <repository-url>
cd sentiment-comparison-app
pip install -r requirements.txt
```

## Usage

To run the application, execute the `main.py` file:

```bash
python src/main.py
```

This will initiate the sentiment analysis process, utilizing the various models implemented in the project.

## Modules

### `src/main.py`
This is the main entry point of the application. It orchestrates the execution of different sentiment analysis methods by calling specific functions from the other modules.

### `src/vader_bert.py`
This module contains functions for performing sentiment analysis using the VADER and BERT models. It includes functionalities for loading data, preprocessing text, analyzing sentiment, and evaluating results.

### `src/bert_fine_tuning.py`
This module is responsible for fine-tuning a BERT model on a sentiment analysis dataset. It handles data preparation, model training, and evaluation, ensuring that the model is trained with the specified parameters.

### `src/distilbert_fine_tuning.py`
Similar to `bert_fine_tuning.py`, this module focuses on fine-tuning a DistilBERT model. It includes functions for data handling, training, and evaluation tailored for DistilBERT.

### `src/distilbert_base.py`
This module implements sentiment analysis using a pre-trained DistilBERT model without fine-tuning. It includes functions for loading the model, processing input data, and generating predictions.

### `src/utils/__init__.py`
This file can contain utility functions or classes that are shared across the other modules, such as data cleaning functions or common configurations.

## Dataset

The dataset used for training and evaluating the sentiment analysis models is located in the `data` directory. It is a processed CSV file containing tweets labeled with sentiment.

## Requirements

The project requires the following libraries:

- `transformers`
- `torch`
- `pandas`
- `scikit-learn`

These dependencies are listed in the `requirements.txt` file.

## Contributing

Contributions to the project are welcome. Please submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for details.