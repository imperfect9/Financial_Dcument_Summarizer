import pandas as pd
from transformers import pipeline
import matplotlib.pyplot as plt

# Load data (replace 'financial_data.csv' with your uploaded file name if different)
try:
    df = pd.read_csv('financial_data.csv')  # Kaggle SEC dataset
except FileNotFoundError:
    print("Please upload 'financial_data.csv' from Kaggle or EDGAR")
    # To exit in Colab, you can just stop here
    raise

# Assume the dataset has a column 'report_text'; adjust if yours is different (e.g., 'text' or 'filing')
if 'report_text' not in df.columns:
    print("Dataset missing 'report_text' column. Please check or rename columns.")
    raise ValueError("Missing column")

documents = df['report_text'].tolist()[:5]  # Small batch for testing (increase for more data)

# Setup summarizer (using DistilBART for efficient summarization; BERT can be swapped for classification)
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

# Summarize documents (loop to handle each report)
summaries = []
for doc in documents:
    try:
        summary = summarizer(doc[:1024], max_length=50, min_length=10, do_sample=False)[0]['summary_text']  # Truncate long docs
        summaries.append(summary)
    except Exception as e:
        print(f"Error summarizing document: {e}")
        summaries.append("Summary error")

# Extract revenue (simplified regex for demonstration; adjust pattern as needed)
metrics = pd.DataFrame({'Summary': summaries})
metrics['revenue'] = metrics['Summary'].str.extract(r'(\$\d+\.?\d*[MB]?)').fillna('0')  # Matches $X.XM or $X.XB

# Clean revenue for plotting (remove $ and convert M/B to numbers)
def clean_revenue(val):
    if 'M' in val:
        return float(val.replace('$', '').replace('M', '')) * 1e6
    elif 'B' in val:
        return float(val.replace('$', '').replace('B', '')) * 1e9
    else:
        return float(val.replace('$', ''))

metrics['revenue_numeric'] = metrics['revenue'].apply(clean_revenue)

# Visualize
plt.bar(metrics.index, metrics['revenue_numeric'])
plt.title('Revenue Trends from Summaries')
plt.xlabel('Document Index')
plt.ylabel('Revenue ($)')
plt.show()

# Save summaries
metrics.to_csv('summaries_output.csv', index=False)
print("Summaries saved to 'summaries_output.csv'. Download from Files sidebar.")