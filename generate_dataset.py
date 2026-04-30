import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Number of samples
n_samples = 5000

# Generate customer IDs
customer_ids = [f'Customer_{i:04d}' for i in range(1, n_samples + 1)]

# Demographics
genders = np.random.choice(['Male', 'Female'], n_samples)
senior_citizens = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])  # 20% senior citizens
partners = np.random.choice(['Yes', 'No'], n_samples, p=[0.5, 0.5])
dependents = np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7])

# Tenure (months)
tenures = np.random.exponential(scale=30, size=n_samples).astype(int)
tenures = np.clip(tenures, 1, 72)  # Between 1 and 72 months

# Services
phone_services = np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1])
multiple_lines = np.random.choice(['Yes', 'No', 'No phone service'], n_samples, 
                                  p=[0.4, 0.5, 0.1])

internet_services = np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, 
                                     p=[0.4, 0.4, 0.2])

# Internet-related services (conditional on having internet)
has_internet = internet_services != 'No'
online_security = np.where(has_internet, 
                          np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]), 
                          'No internet service')
online_backup = np.where(has_internet, 
                        np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]), 
                        'No internet service')
device_protection = np.where(has_internet, 
                            np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]), 
                            'No internet service')
tech_support = np.where(has_internet, 
                       np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]), 
                       'No internet service')
streaming_tv = np.where(has_internet, 
                       np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]), 
                       'No internet service')
streaming_movies = np.where(has_internet, 
                           np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]), 
                           'No internet service')

# Contract and billing
contracts = np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, 
                            p=[0.55, 0.25, 0.2])
paperless_billing = np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4])
payment_methods = np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], 
                                  n_samples, p=[0.3, 0.2, 0.25, 0.25])

# Charges
monthly_charges = np.random.uniform(20, 120, n_samples)

# Total charges calculation (approximate)
total_charges = monthly_charges * tenures + np.random.normal(0, 50, n_samples)
total_charges = np.maximum(total_charges, monthly_charges)  # At least one month

# Churn (target variable) - more likely for certain conditions
churn_prob = 0.2  # Base churn rate
# Increase probability for month-to-month contracts, higher charges, no tech support, etc.
churn_prob += 0.1 * (contracts == 'Month-to-month')
churn_prob += 0.05 * (monthly_charges > 80)
churn_prob -= 0.05 * (tech_support == 'Yes')
churn_prob += 0.05 * (senior_citizens == 1)
churn_prob = np.clip(churn_prob, 0, 1)

churns = np.random.binomial(1, churn_prob, n_samples)
churns = np.where(churns == 1, 'Yes', 'No')

# Create DataFrame
df = pd.DataFrame({
    'customerID': customer_ids,
    'gender': genders,
    'SeniorCitizen': senior_citizens,
    'Partner': partners,
    'Dependents': dependents,
    'tenure': tenures,
    'PhoneService': phone_services,
    'MultipleLines': multiple_lines,
    'InternetService': internet_services,
    'OnlineSecurity': online_security,
    'OnlineBackup': online_backup,
    'DeviceProtection': device_protection,
    'TechSupport': tech_support,
    'StreamingTV': streaming_tv,
    'StreamingMovies': streaming_movies,
    'Contract': contracts,
    'PaperlessBilling': paperless_billing,
    'PaymentMethod': payment_methods,
    'MonthlyCharges': np.round(monthly_charges, 2),
    'TotalCharges': np.round(total_charges, 2),
    'Churn': churns
})

# Convert TotalCharges to string (as in original Telco dataset)
df['TotalCharges'] = df['TotalCharges'].astype(str)

# Save to CSV
import os

os.makedirs("data", exist_ok=True)
df.to_csv(os.path.join("data", "churn.csv"), index=False)

print(f"Dataset created with {n_samples} samples and {len(df.columns)} features.")
print("Columns:", list(df.columns))
print("\nFirst 5 rows:")
print(df.head())