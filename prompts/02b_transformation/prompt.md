I am a university student building a data science pipeline for a course project. Integration and cleaning are done. I need your help with the **data transformation** stage (encodings, parsing, derived features). Feature *selection* comes afterwards as a separate stage, so please do not remove columns here unless a transformation replaces them.

**Task.** Binary classification: will a US domestic flight arrive 15+ minutes late (BTS `ArrDel15`)? Inputs may only use information known before departure: schedule, airline, route, and the day's weather at the origin airport and (when the destination is one of the 18 scoped airports) the destination airport.

**How every change is measured.**
- Time split: train on 2018-2019, validation = Jan-Jun 2021, test = Jul-Dec 2021. The validation and test flights and their labels are fixed for every experiment.
- Model: LightGBM (gradient-boosted trees), fixed hyperparameters, native handling of missing values and of pandas categorical columns, early stopping on validation, threshold chosen on validation to maximise F1.
- Main metric: F1 of the "delayed" class on the test set.
- Scores so far: baseline (raw integrated data) test F1 = 0.3539; after cleaning = 0.3567.

The cleaned columns (types, cardinality, nulls, examples) are listed in the data context below. Note that `CRSDepTime`/`CRSArrTime` are still 'HHMM' text and that text columns are passed to LightGBM as categoricals.

**Please answer:**
1. Which transformations do you recommend, in priority order? For each: the exact transformation, the columns it applies to, and why it should help *a gradient-boosted tree* in particular (many transformations that help linear models do nothing for trees).
2. How should the high-cardinality categorical columns (`Tail_Number`, flight numbers, airports, routes) be encoded for LightGBM? Native categorical, frequency/target encoding, or something else? How would you avoid leakage and overfitting?
3. Which derived features would you add from the existing columns only, with no new data sources: calendar (holidays, ...), schedule (hour, congestion), route, weather (thresholds, interactions, ...)? Mark which ones need statistics *learned from the training data*, and say how to compute them without leaking validation/test information.
4. How should the time columns be represented, and what about flights that cross midnight or time zones?
5. Is there anything in the current representation that hides useful information from the model, or that will not transfer from 2018-2019 to 2021?
6. For each transformation, predict whether test F1 will go up, down or stay the same, and roughly by how much.

Answer in Markdown, with pandas snippets where they help. Be concrete and say when you are unsure.

---

{{CONTEXT}}
