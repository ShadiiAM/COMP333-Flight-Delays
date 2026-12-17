# COMP 333 Project — Requirements

Deliverables: **Phase 1 report (PDF)**, then the **final presentation**. There are no other phases.

**Our topic:** Analyze and predict flight delays based on weather conditions (classification).

---

## Project Requirements

1. **Choose a topic and define the task**, e.g.:
   - Energy Demand Forecasting
   - Fraud Detection in Finance
   - Stock Market Prediction
   - Student Performance Prediction

2. **Determine datasets from different data sources.** Examples of open data sources:
   - Kaggle Datasets
   - Google Dataset Search
   - Open data portals, such as https://donnees.montreal.ca, https://www.donneesquebec.ca, Data.gov, AWS Public Datasets, IMDb Datasets

3. **Identify different systems and tools to use in your project:**
   - Data Science Platforms: Databricks, Google Colab, Microsoft Azure Notebooks, Dataiku, or Apache Zeppelin
   - Data Preparation and ETL Tools: Scikit-learn, Pandas, Feature-engine, Tableau, Alteryx, Power BI, Talend
   - You can also try KGFarm: https://github.com/CoDS-GCS/KGFarm
   - Use Data Lake Platforms, such as Delta Lake, AWS Glue Data Catalog and Azure Data Catalog

4. **Your project should show solutions to different challenges:**
   - Data Integration
   - Data cleaning and transformation
   - Data visualization and ETL
   - Modelling and deploying the model with your application

---

## Phase 1 — Report (PDF)

### A. Main topic and definition of the data science task
- What is the prediction task?
- Is it a classification or regression task?

### B. Summary of the collected datasets
- An ERD for the main entities and the relationships among them
- The data source used to collect the data
- Statistics, such as # files, # tables, # columns, total size in MB

### C. Data Integration
- Report any process performed to integrate the datasets
- Provide examples of some data integration cases
- Detect functional dependencies in the collected datasets and show some examples

### D. Data Preparation
- Report any process performed to deal with null data
- Provide examples of some of these cases
- Perform outlier detection and provide some examples
- Report any process performed for data transformation

### E. Tools
- Report a set of tools or systems you plan to use

---

## Checklist

Phase 1 content is drafted in [`report/phase1_report.md`](report/phase1_report.md); see [`docs/SUMMARY.md`](docs/SUMMARY.md) for a summary of the work.

- [x] A — Task definition (target: arrival delay ≥ 15 min, binary classification)
- [x] B — ERD (`figures/erd.png`, generated from the database keys)
- [x] B — Data sources listed (6 sources)
- [x] B — Dataset statistics (# files, # tables, # columns, MB)
- [x] C — Integration process described
- [x] C — Integration examples (12 cases)
- [x] C — Functional dependencies with examples (SQL verification + Desbordante discovery)
- [x] D — Null handling + examples
- [x] D — Outlier detection + examples
- [x] D — Transformations
- [x] E — Tools
- [ ] Phase 1 report exported to PDF
- [ ] Presentation — trained model
- [ ] Presentation — deployed application
- [ ] Presentation — visualizations
