# Customer Segmentation Project

A beginner-friendly Python project that groups customers by demographic and shopping behavior using **K-Means clustering**.

## Project contents
- `data/customers.csv` — sample dataset of 500 fictional customers.
- `src/segment_customers.py` — data preprocessing, K-Means clustering, segment profiling, and PCA chart.
- `requirements.txt` — Python libraries required.
- `outputs/` — created automatically when you run the program.

## Dataset columns
- `CustomerID`: unique customer identifier
- `Age`, `Gender`, `CityTier`: demographic information
- `AnnualIncome`: estimated annual income
- `AnnualSpend`: annual customer spending
- `StoreVisitsPerMonth`: monthly store visits
- `OrdersPerYear`: yearly orders

## How to run (Windows)
1. Install Python 3.10 or newer.
2. Extract the ZIP file.
3. Open Command Prompt or PowerShell inside the extracted `customer_segmentation_project` folder.
4. Install the required packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Run the project:

   ```bash
   python src/segment_customers.py
   ```

6. Open the `outputs` folder to view:
   - `customer_segments.csv` — each customer with their assigned segment.
   - `segment_summary.csv` — average profile of each segment.
   - `customer_segments.png` — visual cluster chart.

## Method used
1. Load the customer dataset.
2. Standardize numeric features and encode categorical features.
3. Apply K-Means with four clusters.
4. Profile each cluster using average customer behavior.
5. Use PCA to plot the segments in two dimensions.

## Important note
The included data is **synthetic sample data**, not real customer records. The four-cluster setting is a starting point for learning. For a real business dataset, choose features carefully and test different cluster counts (for example, using the elbow method and silhouette score).

## Suggested project conclusion
"Customer segmentation helps a business understand different customer groups based on their demographic details and purchasing behavior. The business can use these insights to design targeted offers, improve customer engagement, and build customer loyalty."
