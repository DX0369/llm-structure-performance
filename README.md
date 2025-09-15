# From Parameters to Performance: A Data-Driven Study on LLM Structure and Development

[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Hugging%20Face-yellow)](https://huggingface.co/datasets/DX0369/LLM-Structure-Performance-Dataset) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**This is the official repository for the paper: "From Parameters to Performance: A Data-Driven Study on LLM Structure and Development".**

### Abstract

Large language models (LLMs) have achieved remarkable success across various domains, driving significant technological advancements and innovations. Despite the rapid growth in model scale and capability, systematic, data-driven research on how structural configurations affect performance remains scarce. To address this gap, we present a large-scale dataset encompassing diverse open-source LLM structures and their performance across multiple benchmarks. Leveraging this dataset, we conduct a systematic, data mining-driven analysis to validate and quantify the relationship between structural configurations and performance. Our work aims to guide the targeted development and application of future models.

### Main Contributions

1.  **Large-Scale LLM Structure and Performance Dataset**: We introduce a comprehensive dataset containing structural configurations and performance metrics for a wide range of open-source LLMs. The dataset is available at [Hugging Face](https://huggingface.co/datasets/DX0369/LLM-Structure-Performance-Dataset).
2.  **Quantitative Study on Structure's Impact**: We provide a large-scale, quantitative validation of how structural configurations (e.g., layer depth, FFN size) influence LLM performance across different benchmarks.
3.  **Mechanistic Interpretability Validation**: We use layer-pruning and gradient analysis techniques to validate and provide deeper insights into our data-driven findings.

<!-- ### Repository Structure

```
/
├── file/                           # Directory for data files
│   ├── merge_performance_parameter.csv # Pre-included data file
│   └── performance.csv               # Pre-included data file
├── data_obtain.py                  # Script to fetch model metadata from Hugging Face
├── analysis.ipynb                  # Jupyter Notebook for data analysis and visualization
├── regression.ipynb                # Jupyter Notebook for regression experiments
└── requirements.txt                # Python dependencies
``` -->

<!-- ### Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/DX0369/llm-structure-performance.git
    cd llm-structure-performance
    ```
2.  **Create a virtual environment (recommended):**
    ```bash
    conda create -n llm_perf python=3.10
    conda activate llm_perf
    ```
3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ``` -->

### Usage and Reproduction

Follow these steps to reproduce the analysis and figures from the paper.

#### Step 1: Prepare the Data

The repository includes two of the three necessary data files (`file/merge_performance_parameter.csv` and `file/performance.csv`). The third file, `file/model_info.csv`, can be download from: [![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Hugging%20Face-yellow)](https://huggingface.co/datasets/DX0369/LLM-Structure-Performance-Dataset).

(Optional) Fetching New Model Data

The data_obtain.py script is provided for users who wish to gather the latest model information directly from the Hugging Face Hub. This step is not necessary to reproduce the original paper's results.

1.  **Create `models_list.txt`**: This file should contain the list of Hugging Face model IDs you want to analyze, with one ID per line. The `data_obtain.py` script will read from this file.

2.  **Set Your Hugging Face Token**: For reliable access to the Hugging Face API, set your token as an environment variable.

    ```bash
    export HF_TOKEN='your_hf_token_here'
    ```

3.  **Run the data fetching script**: This will create the `file/model_info.csv` file.

    ```bash
    python data_obtain.py
    ```

#### Step 2: Run the Analysis Notebooks

Once all data files are in the `file/` directory, you can run the Jupyter Notebooks to perform the analysis and generate the visualizations. We recommend using Jupyter Lab or Jupyter Notebook.

1.  **Launch Jupyter:**

    ```bash
    jupyter lab
    ```

2.  **Run `analysis.ipynb`**: Open and run the cells in this notebook to reproduce the analysis and visualizations.

3.  **Run `regression.ipynb`**: Open and run the cells in this notebook to reproduce the regression experiments.