I am a university student building a data science pipeline for a course project, and I want your recommendation before I collect any data.

**Task.** Binary classification: predict whether a US domestic flight will arrive 15 minutes or more late, using only information known before departure: the flight's schedule, airline, route (origin and destination airports), and the weather on the day of the flight at the departure and arrival airports. Period: 2018-01-01 to 2021-12-31.

**Constraints.**
- Free, publicly downloadable data only (Kaggle, government open data and similar are fine).
- It must be possible to process on one laptop (DuckDB / pandas).
- I need daily weather (temperature, precipitation, snow, wind, pressure if possible) that can be linked to airports.
- The flight data must allow a correct target: an arrival delay of 15+ minutes as defined by the official statistics.

**Please answer:**
1. Which concrete datasets would you use for (a) flights, (b) weather, (c) airport metadata such as coordinates, (d) airline names? Give the exact dataset names, publishers and URLs or Kaggle slugs you know.
2. For each one: its main strengths, its known limitations or pitfalls, and whether it covers 2018-2021.
3. If there are several candidate flight datasets (official source vs. pre-processed copies on Kaggle), which one would you pick, and why? What could go wrong with each?
4. What should I check right after downloading, to be sure each dataset is complete and trustworthy for this task?
5. Your final recommended set of sources, in one short list.

Answer in Markdown. Be specific; say clearly when you are unsure about a detail.
