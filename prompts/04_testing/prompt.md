I am a university student building a data science pipeline for a course project. I need your help with the **testing and verification** stage: how to prove that the pipeline and its reported results are correct.

**The pipeline.**
1. **Raw data:** 6 public sources (BTS on-time flights, Meteostat and NOAA GHCN daily weather, OurAirports, two Kaggle tables), about 11 GB, loaded into DuckDB and filtered to 2018-2021 and 18 departure airports (6.25 M flights).
2. **Integration:** airports to the nearest weather station by coordinates; cities to Meteostat by (city, state); one weather row per airport per day; flights joined to origin and destination weather by (airport, date).
3. **Cleaning:** unit conversion, plausibility ranges, source fallback (GHCN first, Meteostat second), imputation of a few weather gaps, repair or exclusion of flights with contradictory time columns (training rows only).
4. **Transformation:** time parsing, cyclic encodings, calendar/holiday features, route, schedule congestion counts, weather interactions.
5. **Feature selection**, then **LightGBM**, with a time split: train 2018-2019, validation Jan-Jun 2021, test Jul-Dec 2021. Threshold tuned on validation. Main metric: F1 of the delayed class.
6. **The same pipeline exists twice:** as SQL (DuckDB, the original) and as a pandas re-implementation that also runs in a Google Colab notebook from compact Parquet extracts. A Streamlit app recomputes the features for a single flight entered by a user and calls the saved model.
7. **Reported results:** an improvement table (baseline on raw data, then after cleaning, transformation and feature selection, each retrained) and a comparison against an LLM that predicts the labels directly from the data.
8. **LLM involvement:** two LLMs gave advice at every stage, and some of their claims were adopted after checking.

**Please answer:**
1. Which automated tests would you write, grouped as data tests (schema, row counts, keys, ranges), unit tests (single functions), integration/parity tests (SQL vs pandas, training vs app features) and model tests (leakage, reproducibility, sanity)? Be specific: what each test asserts.
2. How can I prove there is no target leakage, both from post-departure columns and from the validation/test period (e.g. statistics computed over all years)?
3. How should I check that the improvements in the table are real and not noise, given differences of 0.003-0.01 in F1?
4. How do I verify that the Colab notebook reproduces the local results?
5. How should claims made by an LLM (about the data, about units, about what a column means) be verified before they are acted on?
6. What would convince a sceptical grader that the final reported numbers are trustworthy? Give a short checklist.

Answer in Markdown, with pytest snippets where they help. Be concrete.
