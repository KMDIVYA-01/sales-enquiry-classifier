# Sales Enquiry Classifier

## Project Description
A web-based Machine Learning text classification application that automatically analyses customer enquiry messages for an electronics company and categorises them into five sales-related categories.

## Objective
To replace manual reading and sorting of customer enquiries with an automated supervised Machine Learning model accessible through a clean web interface and REST API.

## Technologies Used
- **Backend:** Python, Flask
- **Machine Learning:** Scikit-learn, Pandas, Joblib
- **Frontend:** HTML, CSS, JavaScript (Fetch API)

## Machine Learning Algorithm
- **Feature Extraction:** TF-IDF Vectorizer (unigrams and bigrams)
- **Classifier:** Logistic Regression
- **Saved Model:** `sales_enquiry_model.joblib`

## Dataset Description
`dataset.csv` contains 150 original customer enquiry sentences across five balanced categories (30 each):
1. Price Enquiry
2. Product Information
3. Purchase Enquiry
4. Discount Enquiry
5. Delivery Enquiry

Additional student-written sentences can be appended to the bottom of `dataset.csv` before retraining the model.

## Project Folder Structure
```text
sales_enquiry_classifier/
├── app.py
├── train_model.py
├── dataset.csv
├── sales_enquiry_model.joblib
├── requirements.txt
├── README.md
└── templates/
    └── index.html