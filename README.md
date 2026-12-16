# Shopper Spectrum

Customer segmentation using K-means clustering. The repository contains a standalone interactive browser demo and a Python implementation.

## Browser demo

Open [index.html](index.html). Adjust the number of clusters to explore the scatter plot and cluster summaries. The 36 customers are synthetic. The browser implementation scales features to their ranges and runs iterative K-means.

## Python implementation

Install Python 3 and run:

```bash
python -m pip install -r requirements.txt
python cluster.py --clusters 3
python -m unittest test_cluster.py
```

The script writes `customer_segments.csv` and prints cluster centers. It uses pandas, NumPy and scikit-learn with standard scaling.

For your own local CSV, provide numeric `income` and `score` columns:

```bash
python cluster.py --input customers.csv --output segments.csv --clusters 3
```

Use only data you are authorized to process. The included sample generator uses synthetic values.
